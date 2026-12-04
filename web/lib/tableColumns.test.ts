import { describe, expect, test } from 'bun:test'
import { columnWarnings, type TableColumn } from './tableColumns'

const col = (name: string, distinct: number, filled: number, issue: TableColumn['issue']): TableColumn => ({
  name,
  kind: issue ? 'text' : 'number',
  distinct,
  filled,
  issue,
})

describe('columnWarnings', () => {
  test('a table with nothing flagged has no warning', () => {
    expect(columnWarnings([col('age', 70, 45000, null), col('job', 12, 45000, null)], 50)).toEqual([])
  })

  test('identifiers come first, then many-valued columns, each with its counts', () => {
    const warnings = columnWarnings(
      [
        col('city', 60, 1200, 'many_values'),
        col('customer', 1200, 1200, 'identifier'),
        col('comment', 1, 1, 'identifier'),
      ],
      50,
    )
    expect(warnings.map((w) => w.issue)).toEqual(['identifier', 'many_values'])
    expect(warnings[0].title).toBe('Columns look like IDs or free text')
    expect(warnings[0].columns).toEqual(['customer (1,200 values in 1,200 rows)', 'comment (1 value in 1 row)'])
    expect(warnings[1].title).toBe('A column has more than 50 different values')
    expect(warnings[1].columns).toEqual(['city (60 values in 1,200 rows)'])
  })
})
