import { Alert } from '@mantine/core'
import { WarningIcon } from '@phosphor-icons/react'
import { useRunContext } from '@public/components/training/RunContext'

/**
 * Warns before a model is served on raw inputs when its snapshot was built with preprocessing ops.
 *
 * Snapshot preprocessing (standardize, min-max, resize, ...) is applied once, when the snapshot is built. Neither
 * in-app inference, the prediction API nor an export re-applies it, so a model trained on transformed values that
 * is then given raw ones still answers, confidently, and can be wrong without any error (measured in the thesis,
 * experiment E5). Saying so here is the platform's guard until the ops are replayed at serving time.
 */
export function PreprocessingSkewAlert({ where }: { where: 'try' | 'export' }) {
  const { project, run } = useRunContext()
  const snapshot = project.dataset?.versions?.find((v) => v.id === run.datasetVersionId)
  const ops = [...new Set((snapshot?.preprocessingConfig?.ops ?? []).map((op) => op.id))]
  if (ops.length === 0) return null
  return (
    <Alert icon={<WarningIcon size={18} />} color="yellow" title="Inputs are not preprocessed here">
      This model was trained on a snapshot built with preprocessing ({ops.join(', ')}).{' '}
      {where === 'try'
        ? 'Predictions on this page, and through the prediction API, use the input exactly as you give it.'
        : 'An exported model and the prediction API receive the input exactly as it is given.'}{' '}
      Apply the same preprocessing to the input first, or train on a snapshot without preprocessing, otherwise the
      predictions can be wrong without any error.
    </Alert>
  )
}
