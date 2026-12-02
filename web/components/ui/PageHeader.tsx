import { Group, Text, Title } from '@mantine/core'
import type { ReactNode } from 'react'

/**
 * Standard page title + subtitle + optional badges and right-aligned actions, used at the top of
 * every page body. The title is the page's `h1`, at the theme's h3 size (see theme.ts); `sub` makes it a section
 * title under a parent page's own header (Administration > Users), one level down and smaller.
 *
 * It wraps: on a phone the actions drop under the title instead of squeezing it to a letter.
 */
export function PageHeader({
  title,
  description,
  badges,
  actions,
  sub = false,
}: {
  title: ReactNode
  description?: ReactNode
  badges?: ReactNode
  actions?: ReactNode
  sub?: boolean
}) {
  return (
    <Group justify="space-between" align="flex-start" gap="xs">
      <div style={{ minWidth: 0, flex: '1 1 14rem' }}>
        <Group gap="xs" align="center">
          <Title order={sub ? 2 : 1} size={sub ? 'h4' : 'h3'}>
            {title}
          </Title>
          {badges}
        </Group>
        {description && (
          <Text size="xs" c="dimmed" mt={2}>
            {description}
          </Text>
        )}
      </div>
      {actions && (
        <Group gap="xs" wrap="wrap">
          {actions}
        </Group>
      )}
    </Group>
  )
}
