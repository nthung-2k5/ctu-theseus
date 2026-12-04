import { Alert, List, Stack, Text } from '@mantine/core'
import { WarningCircleIcon } from '@phosphor-icons/react'
import { columnWarnings } from '@public/lib/tableColumns'
import type { DatasetHealthReport } from '@public/store/types'

/** The dataset health report's warnings about text columns with too many distinct values; nothing when none. */
export function TableColumnWarnings({
  tabular,
  compact = false,
}: {
  tabular: DatasetHealthReport['tabular'] | undefined
  /** Smaller padding, for the snapshot page's side panel. */
  compact?: boolean
}) {
  if (!tabular) return null
  const warnings = columnWarnings(tabular.columns, tabular.manyValuesThreshold)
  if (warnings.length === 0) return null
  return (
    <Stack gap="xs">
      {warnings.map((w) => (
        <Alert
          key={w.issue}
          icon={<WarningCircleIcon size={16} />}
          color="yellow"
          variant="light"
          p={compact ? 'xs' : undefined}
          title={w.title}
        >
          <List size="xs" spacing={2} mb={6}>
            {w.columns.map((c) => (
              <List.Item key={c}>{c}</List.Item>
            ))}
          </List>
          <Text size="xs">{w.advice}</Text>
        </Alert>
      ))}
    </Stack>
  )
}
