import { ActionIcon, Drawer, Group, Text } from '@mantine/core'
import { useHotkeys } from '@mantine/hooks'
import { modals } from '@mantine/modals'
import { CaretLeftIcon, CaretRightIcon } from '@phosphor-icons/react'
import type { Modality } from '@public/store/types'
import { useCallback, useRef } from 'react'
import type { GroundTruthSpec } from './groundTruth'
import { ItemDetail } from './ItemDetail'
import type { CaptionEditing, DatasetListItem, ItemEditing } from './types'
import { UnsavedChangesContext } from './unsavedChanges'

/** Mounted only while the drawer is open, so j/k and the arrow keys aren't swallowed the rest of the time. */
const StepHotkeys = ({ onPrev, onNext }: { onPrev?: () => void; onNext?: () => void }) => {
  // useHotkeys skips inputs, textareas and selects by default, so typing a caption or number never steps items.
  useHotkeys([
    ['j', () => onNext?.()],
    ['ArrowRight', () => onNext?.()],
    ['k', () => onPrev?.()],
    ['ArrowLeft', () => onPrev?.()],
  ])
  return null
}

/**
 * The per-item detail view for every modality, with prev/next across the page being browsed.
 * `item` is looked up from the live list by the caller, so edits show up here after the refetch;
 * when the item leaves the list (deleted, or edited out of the current filter) the drawer closes.
 */
export function ItemDrawer({
  item,
  position,
  total,
  onPrev,
  onNext,
  onClose,
  modality,
  spec,
  classNameById,
  classColorById,
  captionEditing,
  editing,
}: {
  item: DatasetListItem | null
  /** 1-based position within the current page. */
  position: number
  total: number
  onPrev?: () => void
  onNext?: () => void
  onClose: () => void
  modality: Modality
  spec: GroundTruthSpec
  classNameById: Map<string, string>
  classColorById?: Map<string, string>
  captionEditing?: CaptionEditing
  editing?: ItemEditing
}) {
  // Whether an editor in the open item holds text that is not saved. A ref, not state: nothing renders from it.
  const unsaved = useRef(false)
  const report = useCallback((dirty: boolean) => {
    unsaved.current = dirty
  }, [])
  // Leaving the item (to the next, the previous, or out) drops that text, so ask first when there is some.
  const guarded = (leave?: () => void) =>
    leave &&
    (() => {
      if (!unsaved.current) return leave()
      modals.openConfirmModal({
        title: 'Discard unsaved changes?',
        children: <Text size="sm">This item has changes that were not saved. Leaving it throws them away.</Text>,
        labels: { confirm: 'Discard', cancel: 'Keep editing' },
        confirmProps: { color: 'red' },
        onConfirm: () => {
          unsaved.current = false
          leave()
        },
      })
    })
  const prev = guarded(onPrev)
  const next = guarded(onNext)
  const close = guarded(onClose) as () => void

  return (
    <Drawer
      opened={item !== null}
      onClose={close}
      position="right"
      size="md"
      title={
        <Group gap="xs" wrap="nowrap">
          <ActionIcon variant="subtle" color="gray" onClick={prev} disabled={!prev} aria-label="Previous item (k)">
            <CaretLeftIcon size={16} />
          </ActionIcon>
          <ActionIcon variant="subtle" color="gray" onClick={next} disabled={!next} aria-label="Next item (j)">
            <CaretRightIcon size={16} />
          </ActionIcon>
          <Text fw={600} truncate maw={220}>
            {item?.externalId ?? 'Item details'}
          </Text>
          <Text size="xs" c="dimmed">
            {position} / {total}
          </Text>
        </Group>
      }
    >
      {item && (
        <UnsavedChangesContext.Provider value={report}>
          <StepHotkeys onPrev={prev} onNext={next} />
          <ItemDetail
            key={item.id}
            item={item}
            modality={modality}
            spec={spec}
            classNameById={classNameById}
            classColorById={classColorById}
            captionEditing={captionEditing}
            editing={editing}
          />
        </UnsavedChangesContext.Provider>
      )}
    </Drawer>
  )
}
