/**
 * EvaluationPanel – confusion matrix, per-class stats, and regression
 * metrics for a finished run, plus an entry point into the misclassified-
 * item grid (ErrorAnalysisGrid). This is what closes the loop from "the
 * model is 87% accurate" back to "here are the items it got wrong"
 * (GET /api/runs/{runId}/evaluation and .../evaluation/errors).
 *
 * Axis/class labels always come from `report.idx2str` (the trained model's own
 * class-index order, read off its saved metadata server-side) —
 * never from the project's label_classes list, which has no idea which
 * index the run assigned to which class. See
 * server/omnitrain/domain/evaluate.py's module docstring.
 */

import {
  Badge,
  Button,
  Card,
  Group,
  ScrollArea,
  SimpleGrid,
  Skeleton,
  Stack,
  Text,
  Title,
  Tooltip,
  useComputedColorScheme,
} from '@mantine/core'
import { ChartBarIcon, MagnifyingGlassIcon, WarningCircleIcon } from '@phosphor-icons/react'
import { DataTable, type DataTableColumn, EmptyState } from '@public/components/ui'
import { heatmapColor, heatmapTextColor } from '@public/lib/palette'
import { useRunEvaluation } from '@public/lib/queries'
import type {
  DetectionClassStats,
  EvaluationReport,
  Modality,
  PerClassStats,
  RunEvaluation,
  TrainingRunSummary,
} from '@public/store/types'
import { Fragment, useState } from 'react'
import { ErrorAnalysisGrid } from './ErrorAnalysisGrid'

/** Above this class count the heatmap grid stops being readable — the per-class table below still covers it. */
const MAX_MATRIX_DISPLAY = 20

const METRIC_LABELS: Record<string, string> = {
  accuracy: 'Accuracy',
  macroF1: 'Macro F1',
  // Object detection: mean average precision at IoU 0.5, and averaged over IoU 0.5 to 0.95.
  map50: 'mAP@50',
  map5095: 'mAP@50-95',
  precision: 'Precision',
  recall: 'Recall',
  mae: 'MAE',
  rmse: 'RMSE',
  r2: 'R²',
  loss: 'Loss',
  // Written text (the language-model backend): how close the generated answers are to the written ones.
  exactMatch: 'Exact match',
  tokenF1: 'Token F1',
  rouge1: 'ROUGE-1',
  rouge2: 'ROUGE-2',
  rougeL: 'ROUGE-L',
  perplexity: 'Perplexity',
  // Clustering.
  silhouette: 'Silhouette',
  daviesBouldin: 'Davies-Bouldin',
  calinskiHarabasz: 'Calinski-Harabasz',
  inertiaPerRow: 'Inertia per row',
  // Anomaly detection; the ones after the first two need labelled rows.
  flaggedShare: 'Flagged share',
  meanScore: 'Mean score',
  rocAuc: 'ROC AUC',
  averagePrecision: 'Average precision',
  f1: 'F1',
}

function ClusterSizes({ clusters }: { clusters: NonNullable<EvaluationReport['clusters']> }) {
  const columns: DataTableColumn<(typeof clusters)[number]>[] = [
    {
      key: 'label',
      header: 'Cluster',
      render: (c) => (
        <Text size="sm" fw={600}>
          {c.label}
        </Text>
      ),
    },
    { key: 'size', header: 'Rows', fit: true, render: (c) => c.size },
    { key: 'share', header: 'Share', fit: true, render: (c) => `${(c.share * 100).toFixed(1)}%` },
  ]
  return <DataTable columns={columns} data={clusters} getRowKey={(c) => c.label} />
}

function AnomalyScores({ report }: { report: EvaluationReport }) {
  const { scores, labelled } = report
  return (
    <Stack gap={4}>
      {scores && (
        <Text size="sm" className="tnum">
          Scores run from {scores.min.toFixed(3)} to {scores.max.toFixed(3)}; median {scores.median.toFixed(3)}, 95%
          below {scores.p95.toFixed(3)}. Above 0 is flagged.
        </Text>
      )}
      <Text size="xs" c="dimmed">
        {labelled && labelled.rows > 0
          ? `${labelled.rows} labelled row${labelled.rows === 1 ? '' : 's'} (${labelled.anomalies} anomal${labelled.anomalies === 1 ? 'y' : 'ies'}) score the model.`
          : 'No row of this split is labelled, so only what the model flags can be reported. Label some rows "normal" and "anomaly" to score it.'}
      </Text>
    </Stack>
  )
}

function ConfusionMatrix({ report }: { report: EvaluationReport }) {
  const scheme = useComputedColorScheme('dark')
  const idx2str = report.idx2str ?? []
  const matrix = report.confusionMatrix
  if (!matrix || idx2str.length === 0) return null

  const maxValue = Math.max(1, ...matrix.flat())

  return (
    <ScrollArea>
      <div
        style={{
          display: 'inline-grid',
          gridTemplateColumns: `auto repeat(${idx2str.length}, minmax(2.25rem, 1fr))`,
          gap: 3,
          alignItems: 'center',
        }}
      >
        <div />
        {idx2str.map((label) => (
          <Text key={`col-${label}`} size="xs" c="dimmed" ta="center" title={label} truncate maw={44}>
            {label}
          </Text>
        ))}
        {matrix.map((row, i) => (
          <Fragment key={`row-${idx2str[i] ?? i}`}>
            <Text size="xs" c="dimmed" ta="right" pr="xs" title={idx2str[i]} truncate maw={100}>
              {idx2str[i]}
            </Text>
            {row.map((value, j) => {
              const intensity = value / maxValue
              const isDiagonal = i === j
              return (
                <Tooltip
                  key={`cell-${idx2str[i]}-${idx2str[j]}`}
                  label={`actual ${idx2str[i]} → predicted ${idx2str[j]}: ${value}`}
                >
                  <div
                    style={{
                      aspectRatio: '1',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      borderRadius: 4,
                      fontSize: 11,
                      backgroundColor: heatmapColor(intensity, scheme),
                      color: heatmapTextColor(intensity, scheme),
                      // The diagonal is the correct predictions; outline it since colour alone is not the cue.
                      outline: isDiagonal
                        ? `1px solid ${scheme === 'dark' ? 'rgba(226, 232, 240, 0.35)' : 'rgba(15, 23, 42, 0.45)'}`
                        : undefined,
                    }}
                  >
                    {value > 0 ? value : ''}
                  </div>
                </Tooltip>
              )
            })}
          </Fragment>
        ))}
      </div>
    </ScrollArea>
  )
}

function PerClassTable({ perClass }: { perClass: Record<string, PerClassStats> }) {
  const rows = Object.entries(perClass).map(([label, stats]) => ({ label, ...stats }))
  const columns: DataTableColumn<(typeof rows)[number]>[] = [
    {
      key: 'label',
      header: 'Class',
      render: (r) => (
        <Text size="sm" fw={600}>
          {r.label}
        </Text>
      ),
    },
    { key: 'precision', header: 'Precision', fit: true, render: (r) => r.precision.toFixed(3) },
    { key: 'recall', header: 'Recall', fit: true, render: (r) => r.recall.toFixed(3) },
    { key: 'f1', header: 'F1', fit: true, render: (r) => r.f1.toFixed(3) },
    { key: 'support', header: 'Support', fit: true, render: (r) => r.support },
  ]
  return <DataTable columns={columns} data={rows} getRowKey={(r) => r.label} />
}

/** The per-class table of an object-detection report: average precision rather than F1, objects rather than rows. */
function DetectionClassTable({ perClass }: { perClass: Record<string, DetectionClassStats> }) {
  const rows = Object.entries(perClass).map(([label, stats]) => ({ label, ...stats }))
  const columns: DataTableColumn<(typeof rows)[number]>[] = [
    {
      key: 'label',
      header: 'Class',
      render: (r) => (
        <Text size="sm" fw={600}>
          {r.label}
        </Text>
      ),
    },
    { key: 'precision', header: 'Precision', fit: true, render: (r) => r.precision.toFixed(3) },
    { key: 'recall', header: 'Recall', fit: true, render: (r) => r.recall.toFixed(3) },
    { key: 'ap50', header: 'AP@50', fit: true, render: (r) => r.ap50.toFixed(3) },
    { key: 'ap5095', header: 'AP@50-95', fit: true, render: (r) => r.ap5095.toFixed(3) },
    { key: 'instances', header: 'Objects', fit: true, render: (r) => r.instances },
  ]
  return <DataTable columns={columns} data={rows} getRowKey={(r) => r.label} />
}

export function EvaluationPanel({
  run,
  projectId,
  modality,
}: {
  run: TrainingRunSummary
  projectId: string
  modality: Modality | undefined
}) {
  const isActive = run.status === 'running' || run.status === 'queued'
  const { data, isLoading } = useRunEvaluation(run.id, isActive)
  const [showErrors, setShowErrors] = useState(false)

  if (run.status !== 'succeeded') {
    return (
      <Card withBorder p="lg" radius="md">
        <EmptyState
          icon={ChartBarIcon}
          title="Nothing to evaluate yet"
          description="Available once the run succeeds."
        />
      </Card>
    )
  }

  if (isLoading) {
    return (
      <Card withBorder p="lg" radius="md">
        <Stack gap="md">
          <Skeleton height={24} width={200} />
          <Skeleton height={160} />
        </Stack>
      </Card>
    )
  }

  const evaluation = data?.evaluation as RunEvaluation | undefined

  if (!evaluation) {
    return (
      <Card withBorder p="lg" radius="md">
        <EmptyState
          icon={ChartBarIcon}
          title="No evaluation report"
          description="This run has no evaluation report — it may have been trained before this feature was added."
        />
      </Card>
    )
  }

  if (evaluation.status === 'failed') {
    return (
      <Card withBorder p="lg" radius="md">
        <Group gap="xs" mb="xs">
          <WarningCircleIcon size={16} color="var(--mantine-color-red-6)" />
          <Text size="sm" fw={600} c="red">
            Evaluation failed
          </Text>
        </Group>
        <Text size="sm" c="dimmed">
          {evaluation.failedMessage ?? 'The worker could not produce an evaluation report for this run.'}
        </Text>
      </Card>
    )
  }

  const report = evaluation.report
  if (!report) return null

  if (showErrors) {
    return (
      <ErrorAnalysisGrid
        run={run}
        projectId={projectId}
        modality={modality}
        classNames={report.idx2str ?? []}
        onBack={() => setShowErrors(false)}
      />
    )
  }

  const overallEntries = Object.entries(report.overall).filter(([, value]) => value !== null) as [string, number][]
  const isDetection = report.kind === 'detection'
  const showMatrix = !!report.confusionMatrix && (report.idx2str?.length ?? 0) <= MAX_MATRIX_DISPLAY

  return (
    <Card withBorder p="lg" radius="md">
      <Stack gap="lg">
        <Group justify="space-between" align="flex-start">
          <div>
            <Title order={5}>Evaluation</Title>
            <Text size="xs" c="dimmed">
              Evaluated on the {report.split} split ·{' '}
              {isDetection
                ? `${report.imageCount ?? report.rowCount} image${(report.imageCount ?? report.rowCount) === 1 ? '' : 's'}, ${report.instanceCount ?? 0} labelled object${report.instanceCount === 1 ? '' : 's'}`
                : `${report.rowCount} row${report.rowCount === 1 ? '' : 's'}`}
            </Text>
          </div>
          {report.truncated && (
            <Badge color="yellow" variant="light">
              {report.idx2str?.length ?? 0} classes — matrix hidden
            </Badge>
          )}
        </Group>

        {overallEntries.length > 0 && (
          <SimpleGrid cols={{ base: 2, sm: 4 }} spacing="md">
            {overallEntries.map(([key, value]) => (
              <div key={key}>
                <Text size="xs" c="dimmed" tt="uppercase" fw={600}>
                  {METRIC_LABELS[key] ?? key}
                </Text>
                <Text size="lg" fw={700}>
                  {value.toFixed(3)}
                </Text>
              </div>
            ))}
          </SimpleGrid>
        )}

        {report.kind === 'clustering' && report.clusters && (
          <div data-testid="cluster-sizes">
            <Text size="sm" fw={600} mb="xs">
              Cluster sizes
            </Text>
            <ClusterSizes clusters={report.clusters} />
          </div>
        )}

        {report.kind === 'anomaly' && <AnomalyScores report={report} />}

        {showMatrix && (
          <div>
            <Text size="sm" fw={600} mb={2}>
              Confusion Matrix
            </Text>
            <Text size="xs" c="dimmed" mb="xs">
              Rows are the actual class, columns are the predicted class.
            </Text>
            <ConfusionMatrix report={report} />
          </div>
        )}

        {report.perClass && (
          <div>
            <Text size="sm" fw={600} mb="xs">
              Per-class metrics
            </Text>
            {isDetection ? (
              <DetectionClassTable perClass={report.perClass as Record<string, DetectionClassStats>} />
            ) : (
              <PerClassTable perClass={report.perClass as Record<string, PerClassStats>} />
            )}
          </div>
        )}

        {report.topErrors && report.topErrors.length > 0 && (
          <Group justify="flex-end">
            <Button variant="light" leftSection={<MagnifyingGlassIcon size={14} />} onClick={() => setShowErrors(true)}>
              View {report.topErrors.length} misclassified item{report.topErrors.length === 1 ? '' : 's'}
            </Button>
          </Group>
        )}
      </Stack>
    </Card>
  )
}
