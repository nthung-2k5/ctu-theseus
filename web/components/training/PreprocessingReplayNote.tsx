import { Alert } from '@mantine/core'
import { InfoIcon } from '@phosphor-icons/react'
import { useRunContext } from '@public/components/training/RunContext'

/**
 * Says that a model trained on a preprocessed snapshot gets the same preprocessing when it is used.
 *
 * Snapshot preprocessing (standardize, min-max, resize, ...) is replayed by the server on every input to in-app
 * inference and the prediction API, and by the generated export clients, which read it from preprocessing.json.
 * So raw inputs are what to send; preprocessing them first would apply it twice.
 */
export function PreprocessingReplayNote({ where }: { where: 'try' | 'export' }) {
  const { project, run } = useRunContext()
  const snapshot = project.dataset?.versions?.find((v) => v.id === run.datasetVersionId)
  const ops = [...new Set((snapshot?.preprocessingConfig?.ops ?? []).map((op) => op.id))]
  if (ops.length === 0) return null
  return (
    <Alert icon={<InfoIcon size={18} />} color="blue" title="Preprocessing is applied for you">
      This model was trained on a snapshot built with preprocessing ({ops.join(', ')}). Steps that ran on its training
      split are applied again to every input, so give raw files and values: preprocessing them yourself would apply it
      twice.{' '}
      {where === 'try'
        ? 'This page and the prediction API both do this.'
        : 'The generated clients do this too. Code you write around a bare model must apply the steps listed under datasetPreprocessing in preprocessing.json.'}
    </Alert>
  )
}
