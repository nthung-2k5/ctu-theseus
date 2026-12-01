/**
 * Download a ready snapshot as a dataset. The formats come from GET /api/dataset-export-formats, where each one is a
 * Python class in server/omnitrain/plugins/dataset_export/formats/; an export is built in the background and listed
 * here until it is ready to download.
 */

import { Alert, Badge, Button, Checkbox, Group, Paper, Select, Stack, Table, Text } from '@mantine/core'
import { notifications } from '@mantine/notifications'
import { DownloadSimpleIcon, PackageIcon } from '@phosphor-icons/react'
import { SectionLabel } from '@public/components/ui'
import { apiErrorMessage } from '@public/lib/api/client'
import {
  getCreateDatasetExportMutationOptions,
  getListDatasetFormatsQueryOptions,
  getListVersionExportsQueryKey,
  getListVersionExportsQueryOptions,
} from '@public/lib/api/generated/dataset-export/dataset-export'
import { formatBytes, formatDateTime } from '@public/lib/format'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'

const IN_PROGRESS = ['pending', 'assembling']

const STATUS: Record<string, { label: string; color: string }> = {
  pending: { label: 'Queued', color: 'gray' },
  assembling: { label: 'Building…', color: 'blue' },
  ready: { label: 'Ready', color: 'teal' },
  failed: { label: 'Failed', color: 'red' },
}

export function SnapshotExportPanel({ versionId, augmentedCount }: { versionId: string; augmentedCount: number }) {
  const queryClient = useQueryClient()
  const exportsKey = getListVersionExportsQueryKey(versionId)
  const [chosen, setChosen] = useState<string | null>(null)
  const [includeAugmented, setIncludeAugmented] = useState(false)

  const { data: formatsData } = useQuery(getListDatasetFormatsQueryOptions({ versionId }))
  const formats = formatsData?.formats ?? []
  const format = formats.find((f) => f.id === chosen) ?? formats[0]
  const formatLabel = (id: string) => formats.find((f) => f.id === id)?.label ?? id

  const { data } = useQuery({
    ...getListVersionExportsQueryOptions(versionId),
    refetchInterval: (query) =>
      (query.state.data?.exports ?? []).some((e) => IN_PROGRESS.includes(e.status)) ? 2500 : false,
  })
  const exports = data?.exports ?? []

  const create = useMutation({
    ...getCreateDatasetExportMutationOptions(),
    onSettled: () => queryClient.invalidateQueries({ queryKey: exportsKey }),
    onError: (error) =>
      notifications.show({ title: 'Error', message: apiErrorMessage(error, 'Failed to start export'), color: 'red' }),
  })

  return (
    <Paper p="md">
      <Stack gap="sm">
        <SectionLabel>Export dataset</SectionLabel>
        {formats.length === 0 ? (
          <Text size="sm" c="dimmed">
            No export format is available for this snapshot.
          </Text>
        ) : (
          <Group align="flex-end" gap="sm">
            <Select
              label="Format"
              data={formats.map((f) => ({ value: f.id, label: f.label }))}
              value={format?.id ?? null}
              onChange={setChosen}
              allowDeselect={false}
              w={240}
            />
            {augmentedCount > 0 && (
              <Checkbox
                label={`Include the ${augmentedCount} augmented copies`}
                checked={includeAugmented}
                onChange={(e) => setIncludeAugmented(e.currentTarget.checked)}
                mb={8}
              />
            )}
            <Button
              leftSection={<PackageIcon size={14} />}
              loading={create.isPending}
              disabled={!format}
              onClick={() => format && create.mutate({ versionId, data: { format: format.id, includeAugmented } })}
            >
              Export
            </Button>
          </Group>
        )}
        {format && (
          <Text size="xs" c="dimmed">
            {format.description}
          </Text>
        )}

        {exports.length > 0 && (
          <Table verticalSpacing={4}>
            <Table.Tbody>
              {exports.map((e) => (
                <Table.Tr key={e.id} data-testid={`dataset-export-${e.format}`}>
                  <Table.Td>
                    <Text size="sm">
                      {formatLabel(e.format)}
                      {e.options.includeAugmented ? ' (with augmented copies)' : ''}
                    </Text>
                  </Table.Td>
                  <Table.Td>
                    <Text size="xs" c="dimmed" className="tnum">
                      {formatDateTime(e.createdAt)}
                    </Text>
                  </Table.Td>
                  <Table.Td>
                    <Badge color={STATUS[e.status]?.color ?? 'gray'}>{STATUS[e.status]?.label ?? e.status}</Badge>
                  </Table.Td>
                  <Table.Td ta="right">
                    {e.status === 'ready' && (
                      <Button
                        size="compact-sm"
                        variant="light"
                        color="teal"
                        component="a"
                        href={`/api/dataset-exports/${e.id}/download`}
                        leftSection={<DownloadSimpleIcon size={14} />}
                      >
                        Download{e.byteSize != null ? ` (${formatBytes(e.byteSize)})` : ''}
                      </Button>
                    )}
                    {e.status === 'failed' && (
                      <Alert color="red" p={4}>
                        <Text size="xs">{e.failedMessage ?? 'Export failed'}</Text>
                      </Alert>
                    )}
                  </Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        )}
      </Stack>
    </Paper>
  )
}
