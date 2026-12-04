import type { DatasetHealthReport } from '@public/store/types'

/**
 * Warnings for a table's text columns that one-hot encoding cannot learn much from. The server decides which columns
 * they are (`domain/table_columns.py`, through the dataset health report); this only words the warning.
 */
export type TableColumn = NonNullable<DatasetHealthReport['tabular']>['columns'][number]
export type ColumnIssue = NonNullable<TableColumn['issue']>

export interface ColumnWarning {
  issue: ColumnIssue
  title: string
  /** Each flagged column with its counts, e.g. `customer (120 values in 120 rows)`. */
  columns: string[]
  advice: string
}

const plural = (n: number, word: string) => `${n.toLocaleString('en-US')} ${word}${n === 1 ? '' : 's'}`

export function columnWarnings(columns: readonly TableColumn[], manyValuesThreshold: number): ColumnWarning[] {
  const named = (issue: ColumnIssue) =>
    columns
      .filter((c) => c.issue === issue)
      .map((c) => `${c.name} (${plural(c.distinct, 'value')} in ${plural(c.filled, 'row')})`)
  const warnings: ColumnWarning[] = []
  const ids = named('identifier')
  if (ids.length > 0) {
    warnings.push({
      issue: 'identifier',
      title: ids.length === 1 ? 'A column looks like an ID or free text' : 'Columns look like IDs or free text',
      columns: ids,
      advice:
        'Almost every row has its own value, so the model sees each value once and cannot learn from it (it may ' +
        'memorise the training rows instead). Remove the column from your data; if it holds sentences, a text ' +
        'classification project can learn from them.',
    })
  }
  const many = named('many_values')
  if (many.length > 0) {
    warnings.push({
      issue: 'many_values',
      title: `${many.length === 1 ? 'A column has' : 'Columns have'} more than ${manyValuesThreshold} different values`,
      columns: many,
      advice:
        'Each value becomes a separate input, so values that appear in only a few rows give the model little to go ' +
        'on and make training slower. Group rare values into broader ones (a region instead of a city), or remove ' +
        'the column.',
    })
  }
  return warnings
}
