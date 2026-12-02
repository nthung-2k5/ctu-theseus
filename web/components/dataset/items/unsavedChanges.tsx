import { createContext, useContext, useEffect } from 'react'

/**
 * How an item's editors (a caption, a numeric target, word tags) tell the drawer around them that they hold typed
 * text that is not saved yet. The drawer steps to the next item on j/k and the arrow keys and closes on Escape,
 * and each of those throws the draft away, so it asks first while this says there is one.
 */
export const UnsavedChangesContext = createContext<(dirty: boolean) => void>(() => {})

/** Report `dirty` to the drawer for as long as the calling editor is mounted. */
export function useReportUnsaved(dirty: boolean) {
  const report = useContext(UnsavedChangesContext)
  useEffect(() => {
    report(dirty)
    return () => report(false)
  }, [dirty, report])
}
