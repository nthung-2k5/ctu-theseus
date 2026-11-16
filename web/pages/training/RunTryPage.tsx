import { PlayIcon } from '@phosphor-icons/react'
import { PreprocessingSkewAlert } from '@public/components/training/PreprocessingSkewAlert'
import { useRunContext } from '@public/components/training/RunContext'
import { RunInferencePanel } from '@public/components/training/RunInferencePanel'
import { EmptyState } from '@public/components/ui'

/** Provide an input, run this run's model, and inspect the prediction. */
export function RunTryPage() {
  const { projectId, run, status } = useRunContext()

  if (status !== 'succeeded')
    return (
      <EmptyState
        icon={PlayIcon}
        title="Not ready to try yet"
        description="A model can be tried once its run has finished successfully."
        compact
      />
    )

  return (
    <div className="flex flex-col gap-3">
      <PreprocessingSkewAlert where="try" />
      <RunInferencePanel projectId={projectId} run={run} />
    </div>
  )
}
