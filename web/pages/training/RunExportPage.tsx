import { ActionIcon, Code, CopyButton, Paper, Stack, Tabs, Text, Tooltip } from '@mantine/core'
import { CheckIcon, CopyIcon, ExportIcon } from '@phosphor-icons/react'
import { PreprocessingReplayNote } from '@public/components/training/PreprocessingReplayNote'
import { useRunContext } from '@public/components/training/RunContext'
import { RunExportPanel } from '@public/components/training/RunExportPanel'
import { RunShareAppPanel } from '@public/components/training/RunShareAppPanel'
import { EmptyState, SectionLabel } from '@public/components/ui'
import { getInferenceInputSpec } from '@public/lib/tasks'
import { MONO_STACK } from '@public/theme'
import { Link } from '@tanstack/react-router'
import { predictSnippets } from './snippets'

function Snippet({ code }: { code: string }) {
  return (
    <div style={{ position: 'relative' }}>
      <Code block style={{ fontFamily: MONO_STACK, fontSize: 12 }}>
        {code}
      </Code>
      <CopyButton value={code} timeout={1500}>
        {({ copied, copy }) => (
          <Tooltip label={copied ? 'Copied' : 'Copy'}>
            <ActionIcon
              variant="subtle"
              color={copied ? 'teal' : 'gray'}
              onClick={copy}
              aria-label="Copy snippet"
              style={{ position: 'absolute', top: 6, right: 6 }}
            >
              {copied ? <CheckIcon size={14} /> : <CopyIcon size={14} />}
            </ActionIcon>
          </Tooltip>
        )}
      </CopyButton>
    </div>
  )
}

/**
 * Every way to use this run's model outside the Try tab, grouped by who will use it rather than by technology: an app
 * shared from a link (for people who set nothing up), apps to host yourself, and what developers build on (model files,
 * source kits, the prediction API).
 */
export function RunExportPage() {
  const { project, run, status } = useRunContext()

  if (status !== 'succeeded')
    return (
      <EmptyState
        icon={ExportIcon}
        title="Not ready to share yet"
        description="A model can be shared or packaged once its run has finished successfully."
        compact
      />
    )

  const snippets = predictSnippets(run.id, getInferenceInputSpec(project.task), window.location.origin)

  return (
    <div className="flex flex-col gap-5">
      <Text size="sm" c="dimmed">
        To try the model here, on your own inputs, use the{' '}
        <Link
          to="/project/$projectId/training/$runId/try"
          params={{ projectId: project.id, runId: run.id }}
          style={{ color: 'var(--mantine-color-anchor)' }}
        >
          Try
        </Link>{' '}
        tab.
      </Text>

      <section>
        <SectionLabel mb={6}>Share as an app</SectionLabel>
        <RunShareAppPanel run={run} />
      </section>

      <PreprocessingReplayNote where="export" />

      <section>
        <SectionLabel>Download an app to host yourself</SectionLabel>
        <Text size="xs" c="dimmed" mb={6}>
          The same kind of app as a bundle: put it on your own web server, or build it for an app store. Build a bundle
          once, then download it any time.
        </Text>
        <RunExportPanel run={run} audience="apps" />
      </section>

      <section>
        <SectionLabel>For developers</SectionLabel>
        <Text size="xs" c="dimmed" mb={6}>
          The model file and source code to put it in your own program, each with its preprocessing and a sample to
          check it against.
        </Text>
        <Stack gap="sm">
          <RunExportPanel run={run} audience="developers" />

          <Paper p="md">
            <Stack gap="xs">
              <Text size="sm" fw={600}>
                Prediction API
              </Text>
              <Text size="xs" c="dimmed">
                Or keep the model here and call it over HTTP. Authenticate with an API key (create one under Settings)
                sent as a bearer token. The response is the same prediction the Try tab shows.
              </Text>
              <Tabs defaultValue="curl">
                <Tabs.List>
                  <Tabs.Tab value="curl">curl</Tabs.Tab>
                  <Tabs.Tab value="python">Python</Tabs.Tab>
                </Tabs.List>
                <Tabs.Panel value="curl" pt="xs">
                  <Snippet code={snippets.curl} />
                </Tabs.Panel>
                <Tabs.Panel value="python" pt="xs">
                  <Snippet code={snippets.python} />
                </Tabs.Panel>
              </Tabs>
            </Stack>
          </Paper>
        </Stack>
      </section>
    </div>
  )
}
