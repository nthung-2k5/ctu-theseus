/**
 * Share a run as an app: the one way to use a model that asks nothing of the person using it. The owner switches it
 * on, and anyone with the link (or the QR code) opens the app on a phone or computer and installs it from the
 * browser. The app is the run's Progressive Web App export, hosted by the server on its own origin; predictions still
 * run on the visitor's device (server/omnitrain/services/published_apps.py).
 */

import { Alert, Anchor, Badge, Button, Group, Image, Paper, Stack, Text } from '@mantine/core'
import { modals } from '@mantine/modals'
import { notifications } from '@mantine/notifications'
import {
  ArrowClockwiseIcon,
  ArrowSquareOutIcon,
  DeviceMobileIcon,
  LinkBreakIcon,
  ShareNetworkIcon,
  WarningIcon,
} from '@phosphor-icons/react'
import { CopyField } from '@public/components/ui'
import { apiErrorMessage } from '@public/lib/api/client'
import { getListExportsQueryKey } from '@public/lib/api/generated/export/export'
import {
  getGetRunAppQueryKey,
  getGetRunAppQueryOptions,
  getPublishRunAppMutationOptions,
  getRenewRunAppLinkMutationOptions,
  getUnpublishRunAppMutationOptions,
} from '@public/lib/api/generated/hosted-apps/hosted-apps'
import type { PublishedAppOut } from '@public/lib/api/generated/models'
import type { TrainingRunSummary } from '@public/store/types'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import QRCode from 'qrcode'
import { useEffect, useState } from 'react'

const WHO_CAN_SEE =
  'Anyone with the link can open the app and download the model inside it. A device that has installed the app keeps a working copy even after you stop sharing.'

const STATUS_BADGE: Record<PublishedAppOut['status'], { label: string; color: string }> = {
  building: { label: 'Preparing…', color: 'blue' },
  ready: { label: 'Live', color: 'teal' },
  failed: { label: 'Failed', color: 'red' },
}

function QrCode({ url }: { url: string }) {
  const [src, setSrc] = useState<string>()
  useEffect(() => {
    let current = true
    QRCode.toDataURL(url, { margin: 1, width: 176, errorCorrectionLevel: 'M' }).then((data) => current && setSrc(data))
    return () => {
      current = false
    }
  }, [url])
  return src ? <Image src={src} w={176} h={176} alt="QR code of the app's link" radius="sm" /> : null
}

function LiveApp({ app }: { app: PublishedAppOut }) {
  return (
    <Group align="flex-start" gap="lg" wrap="wrap">
      <QrCode url={app.url} />
      <Stack gap="xs" style={{ flex: '1 1 18rem', minWidth: 0 }}>
        <div>
          <Text size="xs" c="dimmed">
            Link
          </Text>
          <CopyField value={app.url} truncate={false} />
        </div>
        <Text size="sm">To use it, send the link or let someone scan the code with their phone camera:</Text>
        <Text size="sm" component="ol" style={{ paddingLeft: '1.25rem', margin: 0 }}>
          <li>Open the link.</li>
          <li>
            Install it: on Android, <b>Install app</b> or <b>Add to Home screen</b> in the browser menu; on an iPhone,
            Safari's <b>Share</b> button, then <b>Add to Home Screen</b>; on a computer, the install icon in the address
            bar.
          </li>
          <li>Open it from the home screen. After the first visit it works without internet.</li>
        </Text>
        <Group gap="xs">
          <Button
            component="a"
            href={app.url}
            target="_blank"
            rel="noreferrer"
            variant="light"
            leftSection={<ArrowSquareOutIcon size={14} />}
          >
            Open the app
          </Button>
        </Group>
      </Stack>
    </Group>
  )
}

export function RunShareAppPanel({ run }: { run: TrainingRunSummary }) {
  const queryClient = useQueryClient()
  const queryKey = getGetRunAppQueryKey(run.id)
  const { data, isLoading } = useQuery({
    ...getGetRunAppQueryOptions(run.id),
    refetchInterval: (query) => (query.state.data?.app?.status === 'building' ? 2500 : false),
  })
  const app = data?.app ?? null

  const settle = () => {
    queryClient.invalidateQueries({ queryKey })
    // Publishing builds the Progressive Web App export, which the download list shows too.
    queryClient.invalidateQueries({ queryKey: getListExportsQueryKey(run.id) })
  }
  const onError = (title: string) => (error: unknown) =>
    notifications.show({ title, message: apiErrorMessage(error, title), color: 'red' })

  const publish = useMutation({
    ...getPublishRunAppMutationOptions(),
    onSettled: settle,
    onError: onError('Could not share the app'),
  })
  const renew = useMutation({
    ...getRenewRunAppLinkMutationOptions(),
    onSettled: settle,
    onSuccess: () => notifications.show({ title: 'New link', message: 'The old link no longer works.', color: 'blue' }),
    onError: onError('Could not replace the link'),
  })
  const unpublish = useMutation({
    ...getUnpublishRunAppMutationOptions(),
    onSettled: settle,
    onSuccess: () => notifications.show({ title: 'Sharing stopped', message: 'The link no longer works.' }),
    onError: onError('Could not stop sharing'),
  })

  const confirmPublish = () =>
    modals.openConfirmModal({
      title: 'Share this model as an app?',
      children: (
        <Stack gap="xs">
          <Text size="sm">
            {run.name} becomes an app at a public link. It runs on the visitor's own device; nothing they put in is sent
            to this server.
          </Text>
          <Text size="sm">{WHO_CAN_SEE}</Text>
        </Stack>
      ),
      labels: { confirm: 'Share as an app', cancel: 'Cancel' },
      onConfirm: () => publish.mutate({ runId: run.id }),
    })
  const confirmRenew = () =>
    modals.openConfirmModal({
      title: 'Replace the link?',
      children: (
        <Text size="sm">
          The current link and QR code stop working at once; people you sent them to need the new one. Devices that
          already installed the app keep their copy.
        </Text>
      ),
      labels: { confirm: 'Make a new link', cancel: 'Cancel' },
      onConfirm: () => renew.mutate({ runId: run.id }),
    })
  const confirmUnpublish = () =>
    modals.openConfirmModal({
      title: 'Stop sharing the app?',
      children: (
        <Text size="sm">
          The link stops working at once. Devices that already installed the app keep a working copy; that cannot be
          taken back.
        </Text>
      ),
      labels: { confirm: 'Stop sharing', cancel: 'Cancel' },
      confirmProps: { color: 'red' },
      onConfirm: () => unpublish.mutate({ runId: run.id }),
    })

  if (isLoading || !data) return null

  if (!app) {
    return (
      <Paper p="md" data-testid="share-app">
        <Stack gap="xs">
          <Group gap="xs">
            <DeviceMobileIcon size={18} />
            <Text fw={600} size="sm">
              An app anyone can open from a link
            </Text>
          </Group>
          <Text size="sm" c="dimmed">
            For people who will not set anything up: they open a link or scan a QR code, install the app from their
            browser, and use the model on their phone or computer, even offline.
          </Text>
          {data.unavailableReason ? (
            <Text size="sm" c="dimmed" fs="italic">
              {data.unavailableReason}
            </Text>
          ) : (
            <Group>
              <Button leftSection={<ShareNetworkIcon size={14} />} loading={publish.isPending} onClick={confirmPublish}>
                Share as an app
              </Button>
            </Group>
          )}
        </Stack>
      </Paper>
    )
  }

  const badge = STATUS_BADGE[app.status]
  return (
    <Paper p="md" data-testid="share-app">
      <Stack gap="sm">
        <Group justify="space-between" wrap="nowrap">
          <Group gap="xs">
            <DeviceMobileIcon size={18} />
            <Text fw={600} size="sm">
              Shared as an app
            </Text>
            <Badge color={badge.color}>{badge.label}</Badge>
          </Group>
          <Group gap="xs">
            <Button
              size="xs"
              variant="subtle"
              color="gray"
              leftSection={<ArrowClockwiseIcon size={12} />}
              loading={renew.isPending}
              onClick={confirmRenew}
            >
              New link
            </Button>
            <Button
              size="xs"
              variant="subtle"
              color="red"
              leftSection={<LinkBreakIcon size={12} />}
              loading={unpublish.isPending}
              onClick={confirmUnpublish}
            >
              Stop sharing
            </Button>
          </Group>
        </Group>

        {app.status === 'ready' && <LiveApp app={app} />}
        {app.status === 'building' && (
          <Text size="sm" c="dimmed">
            Preparing the app. This usually takes a minute; the link is{' '}
            <Anchor href={app.url} target="_blank" rel="noreferrer" size="sm">
              {app.url}
            </Anchor>{' '}
            and works as soon as it is ready.
          </Text>
        )}
        {app.status === 'failed' && (
          <Alert color="red" icon={<WarningIcon size={16} />} title="The app could not be built">
            <Stack gap="xs" align="flex-start">
              <Text size="sm">{app.failedMessage}</Text>
              <Button
                size="xs"
                variant="light"
                color="red"
                loading={publish.isPending}
                onClick={() => publish.mutate({ runId: run.id })}
              >
                Try again
              </Button>
            </Stack>
          </Alert>
        )}

        <Text size="xs" c="dimmed">
          {WHO_CAN_SEE}
        </Text>
      </Stack>
    </Paper>
  )
}
