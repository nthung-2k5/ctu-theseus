import { ScrollArea, Table } from '@mantine/core'
import type { ReactNode } from 'react'
import { EmptyState } from './EmptyState'

export interface DataTableColumn<T> {
  key: string
  header: ReactNode
  fit?: boolean
  render: (row: T) => ReactNode
}

/**
 * A `fit` column takes the width of what is in it and never less (the `fit-cell` class, in global.css, stops a
 * badge's label from being squeezed to "S…" on a narrow screen: the table scrolls sideways instead).
 */
const FIT_CELL = { width: 'fit-content', whiteSpace: 'nowrap' } as const

/** Loading/empty/render-rows boilerplate shared by every table in the app (pool items, split items, ...). */
export function DataTable<T>({
  columns,
  data,
  getRowKey,
  loading,
  emptyMessage = 'No items yet',
  onRowClick,
}: {
  columns: DataTableColumn<T>[]
  data: T[]
  getRowKey: (row: T) => string
  loading?: boolean
  emptyMessage?: ReactNode
  onRowClick?: (row: T) => void
}) {
  if (loading) return <EmptyState loading compact />
  if (data.length === 0) return <EmptyState description={emptyMessage} compact />

  return (
    <ScrollArea>
      <Table highlightOnHover withTableBorder verticalSpacing={6}>
        <Table.Thead>
          <Table.Tr>
            {columns.map((c) => (
              <Table.Th key={c.key} className={c.fit ? 'fit-cell' : undefined} style={c.fit ? FIT_CELL : undefined}>
                {c.header}
              </Table.Th>
            ))}
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {data.map((row) => (
            <Table.Tr
              key={getRowKey(row)}
              onClick={onRowClick ? () => onRowClick(row) : undefined}
              style={onRowClick ? { cursor: 'pointer' } : undefined}
            >
              {columns.map((c) => (
                <Table.Td key={c.key} className={c.fit ? 'fit-cell' : undefined} style={c.fit ? FIT_CELL : undefined}>
                  {c.render(row)}
                </Table.Td>
              ))}
            </Table.Tr>
          ))}
        </Table.Tbody>
      </Table>
    </ScrollArea>
  )
}
