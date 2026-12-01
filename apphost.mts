// Aspire TypeScript AppHost
// For more information, see: https://aspire.dev

import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createBuilder, OtlpProtocol } from './.aspire/modules/aspire.mjs'
import CONSTANTS from './schema/constants.json' with { type: 'json' }

const builder = await createBuilder()

const jwtSecret = process.env.JWT_SECRET
if (!jwtSecret) {
  throw new Error('JWT_SECRET is not set. Add it to .env (e.g. `openssl rand -base64 32`) before running the AppHost.')
}

const db = await builder
  .addPostgres('database')
  // uuidv7() is a Postgres-side column default (the schema relies on it), so this needs Postgres 18.
  .withImageTag('18')
  // The volume and database names below predate the OmniTrain rename and are kept: they identify data that already
  // exists on disk. Renaming either would start an empty database next to the old one.
  .withDataVolume({
    name: 'ctu-theseus-database',
    isReadOnly: false,
  })
  .withPgAdmin()
  // The resource name sets the env var Aspire injects (CTU_OMNITRAIN_DB_URI); databaseName is the real Postgres database.
  .addDatabase('ctu-omnitrain-db', { databaseName: 'ctu-theseus-db' })

const s3AccessKey = await builder.addParameter('s3-access-key', {
  secret: true,
  value: process.env.S3_ACCESS_KEY ?? 'ctu-omnitrain',
})
const s3SecretKey = await builder.addParameter('s3-secret-key', {
  secret: true,
  value: process.env.S3_SECRET_KEY ?? 'ctu-omnitrain-secret',
})

// The browser loads images and downloads straight from S3 through presigned URLs, and can only reach the
// host-mapped port. Pin that port so the API can be told the browser-facing address up front
// (S3_PUBLIC_ENDPOINT). In a container (deploy/), the S3_ENDPOINT the API uses is a container-network hostname
// the browser can't resolve, which is why the two are separate settings.
// Override with S3_HOST_PORT if 9000 is taken on your machine.
const s3HostPort = Number(process.env.S3_HOST_PORT ?? 9000)

const rustfs = await builder
  .addRustFs('rustfs', {
    accessKey: s3AccessKey,
    secretKey: s3SecretKey,
    port: s3HostPort,
  })
  // Pre-rename volume name, kept so the buckets' existing objects stay attached (see constants.json bucket names).
  .withDataVolume({
    name: 'ctu-theseus-rustfs',
    isReadOnly: false,
  })
  .addBuckets([CONSTANTS.BUCKET_DATASETS, CONSTANTS.BUCKET_TRAINING, CONSTANTS.BUCKET_MODELS])

const s3Endpoint = await rustfs.getEndpoint('http') // https://github.com/CommunityToolkit/Aspire/blob/ef0aa306095fb4c7fd0c3ad2fc8c92caa18d5e2d/src/CommunityToolkit.Aspire.Hosting.RustFs/RustFsResource.cs#L12

// The whole backend: the REST API, the job queue and model training/export/inference run in this one
// process (a hard requirement, see omnitrain.api.lifespan.assert_single_process). It now runs on the host through
// Aspire's Python support (`uv sync` from server/pyproject.toml, then `main.py`), so it uses the host's
// Python and GPU directly. Postgres and S3 stay in containers; Aspire hands the host process their
// localhost addresses. This is the development stack; production is deploy/ (Docker Compose, server/Dockerfile).

const api = await builder
  .addPythonApp('api', './server', 'main.py')
  .withUv({ args: ['sync', '--frozen'] })
  .withHttpEndpoint({
    name: 'http',
    // No fixed port: Aspire picks a free one and passes it to main.py in PORT.
    env: 'PORT',
  })
  .withHttpHealthCheck({
    path: '/health',
    endpointName: 'http',
  })
  .withReference(db)
  // server/omnitrain/core/telemetry.py uses the OTLP/HTTP exporters. The dashboard's default OTLP endpoint is gRPC-only
  // (it negotiates h2 over TLS), so HTTP clients fail the handshake with "tlsv1 alert no application protocol".
  // This needs ASPIRE_DASHBOARD_OTLP_HTTP_ENDPOINT_URL set in aspire.config.json.
  .withOtlpExporter({ protocol: OtlpProtocol.HttpProtobuf })
  // The API is no longer in a container, so S3_ENDPOINT already resolves to the host-mapped address and is
  // the same one the browser uses; S3_PUBLIC_ENDPOINT is kept explicit all the same.
  // The AppHost is the local development stack. Without this the API refuses its development defaults.
  .withEnvironment('ENVIRONMENT', process.env.ENVIRONMENT || 'development')
  .withEnvironment('S3_ENDPOINT', s3Endpoint)
  .withEnvironment('S3_PUBLIC_ENDPOINT', `http://localhost:${s3HostPort}`)
  // The default (/tmp/omnitrain) would resolve to <current drive>:\tmp\omnitrain on Windows.
  .withEnvironment('TEMP_DIR', join(tmpdir(), 'omnitrain'))
  // Windows consoles default to cp1252, which crashes torch's ONNX exporter when it prints its status emoji.
  .withEnvironment('PYTHONUTF8', '1')
  .withEnvironment('S3_ACCESS_KEY', s3AccessKey)
  .withEnvironment('S3_SECRET_KEY', s3SecretKey)
  .withEnvironment('JWT_SECRET', jwtSecret)
  // Only needed if the browser reaches the app through a host the proxy doesn't forward (see verify_origin).
  .withEnvironment('ALLOWED_ORIGINS', process.env.ALLOWED_ORIGINS ?? '')
  // Comma-separated emails promoted to admin when they register or sign in: how the first admin comes to exist.
  .withEnvironment('OMNITRAIN_ADMIN_EMAILS', process.env.OMNITRAIN_ADMIN_EMAILS ?? '')
  // The administrator created on startup when the database has none. An empty password means the server's
  // development default (it logs a warning saying so).
  .withEnvironment('OMNITRAIN_ADMIN_EMAIL', process.env.OMNITRAIN_ADMIN_EMAIL || 'admin@omnitrain.local')
  .withEnvironment('OMNITRAIN_ADMIN_PASSWORD', process.env.OMNITRAIN_ADMIN_PASSWORD ?? '')
  // Encrypts users' saved Hugging Face tokens. Empty means "derive it from JWT_SECRET" (see services/secrets.py).
  .withEnvironment('OMNITRAIN_SECRETS_KEY', process.env.OMNITRAIN_SECRETS_KEY ?? '')
  .waitFor(db)
  .waitFor(rustfs)

const web = await builder
  .addViteApp('web', './web')
  .withBun()
  .withEndpoint({
    name: 'http',
    port: 5173,
    isProxied: false,
  })
  .waitFor(api)
  .withExternalHttpEndpoints()

await builder
  .addYarp('proxy')
  .withConfiguration(async (config) => {
    await config.addCatchAllRoute(web)
    // A plain container has no service discovery, so route to its endpoint rather than the resource.
    await config.addRoute('/api/{**catch-all}', await api.getEndpoint('http'))
  })
  .withHttpEndpoint({ port: 8080, name: 'http' })
  .withHttpsEndpoint({ port: 6767, name: 'https' })
  .waitFor(api)
  .waitFor(web)

await builder.build().run()
