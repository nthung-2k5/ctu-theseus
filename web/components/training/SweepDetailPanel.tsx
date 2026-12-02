/**
 * SweepDetailPanel – trial leaderboard for one sweep, plus a
 * hyperparameter-vs-score scatter for whichever swept knob is numeric.
 * Every trial is an ordinary training run (see server/omnitrain/services/sweep.py), so
 * this is the Phase 1 evaluation data (the task's headline score and macroF1,
 * already denormalized onto the run) filtered down to one sweep's runs — no
 * separate metrics pipeline for sweeps.
 */

import { ScatterChart } from '@mantine/charts'
import { Anchor, Badge, Button, Card, Group, Select, Stack, Table, Text, Title } from '@mantine/core'
import { notifications } from '@mantine/notifications'
import { ArrowLeftIcon, StopIcon, TrophyIcon } from '@phosphor-icons/react'
import { EmptyState, QueryBoundary, StatusBadge } from '@public/components/ui'
import { cancelSweep as cancelSweepRequest } from '@public/lib/api/generated/sweeps/sweeps'
import { formatHyperparamValue } from '@public/lib/format'
import { useHyperparamLabel, useModelParamNames } from '@public/lib/models'
import { sweepDetailQueryOptions, useSweepDetail } from '@public/lib/queries'
import type { SweepSearchSpace, SweepTrial } from '@public/store/types'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useMemo, useState } from 'react'
import { STATUS_COLORS } from './constants'

const SWEEP_STATUS_COLORS: Record<string, string> = {
  running: 'blue',
  completed: 'teal',
  canceled: 'gray',
}

/** The trial's headline score (accuracy, mAP50, R²...), as the server picked it for the task. */
const trialScore = (trial: SweepTrial) =>
  trial.evaluation?.status === 'success' ? (trial.evaluation.score ?? null) : null

export function SweepDetailPanel({
  projectId,
  sweepId,
  onBack,
  onOpenRun,
}: {
  projectId: string
  sweepId: string
  onBack: () => void
  onOpenRun: (runId: string) => void
}) {
  const { data, isLoading, isError, refetch } = useSweepDetail(sweepId)
  const queryClient = useQueryClient()
  const [scatterKnob, setScatterKnob] = useState<string | null>(null)

  const cancelSweep = useMutation({
    mutationFn: async () => {
      await cancelSweepRequest(sweepId)
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: sweepDetailQueryOptions(sweepId).queryKey })
      notifications.show({ title: 'Sweep canceled', message: 'Every unfinished trial was stopped.', color: 'gray' })
    },
    onError: () => notifications.show({ title: 'Error', message: 'Failed to cancel sweep', color: 'red' }),
  })

  const sweep = data?.sweep
  const trials: SweepTrial[] = data?.trials ?? []
  const searchSpace = (sweep?.searchSpace ?? {}) as SweepSearchSpace

  // Only a numeric knob can drive a scatter x-axis; the model choice (whatever key the backend names it
  // under) is categorical.
  const modelKeys = useModelParamNames(projectId)
  const labelOf = useHyperparamLabel(projectId)
  const numericKnobs = Object.keys(searchSpace).filter((key) => !modelKeys.has(key))
  const effectiveKnob = scatterKnob && numericKnobs.includes(scatterKnob) ? scatterKnob : (numericKnobs[0] ?? null)

  // Every trial trains the same task, so they share one metric; the first scored trial names it.
  const headline = trials.map(trialScore).find((score) => score != null) ?? null
  const scoreLabel = headline?.label ?? 'Score'
  const higherIsBetter = headline?.higherIsBetter ?? true

  const bestTrialId = useMemo(() => {
    let best: { id: string; value: number } | null = null
    for (const trial of trials) {
      const score = trialScore(trial)
      if (score === null) continue
      const value = higherIsBetter ? score.value : -score.value
      if (!best || value > best.value) best = { id: trial.id, value }
    }
    return best?.id
  }, [trials, higherIsBetter])

  const scatterData = useMemo(() => {
    if (!effectiveKnob) return []
    const knob = effectiveKnob
    const points: Record<string, number>[] = []
    for (const trial of trials) {
      const hyperparameters = trial.hyperparameters as Record<string, unknown> | null
      const x = hyperparameters?.[knob]
      const y = trialScore(trial)?.value
      if (typeof x !== 'number' || y === undefined) continue
      points.push({ [knob]: x, score: y })
    }
    return [{ color: 'blue.6', name: 'Trials', data: points }]
  }, [trials, effectiveKnob])

  return (
    <Card withBorder p="lg" radius="md">
      <Stack gap="lg">
        <Group justify="space-between">
          <Group gap="sm">
            <Button variant="subtle" color="gray" size="xs" leftSection={<ArrowLeftIcon size={14} />} onClick={onBack}>
              Back to sweeps
            </Button>
            <Title order={5}>{sweep?.name ?? 'Sweep'}</Title>
            {sweep && (
              <Badge variant="light" color={SWEEP_STATUS_COLORS[sweep.status] ?? 'gray'} tt="capitalize">
                {sweep.status}
              </Badge>
            )}
          </Group>
          {sweep?.status === 'running' && (
            <Button
              size="xs"
              color="red"
              variant="light"
              leftSection={<StopIcon weight="fill" size={14} />}
              loading={cancelSweep.isPending}
              onClick={() => cancelSweep.mutate()}
            >
              Cancel Sweep
            </Button>
          )}
        </Group>

        <QueryBoundary isLoading={isLoading} isError={isError} onRetry={() => refetch()}>
          {trials.length === 0 ? (
            <EmptyState title="No trials yet" description="This sweep hasn't dispatched any trials." compact />
          ) : (
            <Stack gap="lg">
              {numericKnobs.length > 0 && scatterData[0]?.data.length > 0 && (
                <div>
                  <Group justify="space-between" mb="xs">
                    <Text size="sm" fw={600}>
                      {scoreLabel} vs. {effectiveKnob ? labelOf(effectiveKnob) : ''}
                    </Text>
                    {numericKnobs.length > 1 && (
                      <Select
                        size="xs"
                        w={180}
                        data={numericKnobs.map((knob) => ({ value: knob, label: labelOf(knob) }))}
                        value={effectiveKnob}
                        onChange={setScatterKnob}
                        allowDeselect={false}
                      />
                    )}
                  </Group>
                  {effectiveKnob && (
                    <ScatterChart
                      h={220}
                      data={scatterData}
                      dataKey={{ x: effectiveKnob, y: 'score' }}
                      xAxisLabel={labelOf(effectiveKnob)}
                      withLegend={false}
                    />
                  )}
                </div>
              )}

              <Table.ScrollContainer minWidth={640}>
                <Table verticalSpacing="sm" highlightOnHover>
                  <Table.Thead>
                    <Table.Tr>
                      <Table.Th>Trial</Table.Th>
                      <Table.Th>Status</Table.Th>
                      <Table.Th>{scoreLabel}</Table.Th>
                      <Table.Th>Macro F1</Table.Th>
                      <Table.Th>Hyperparameters</Table.Th>
                    </Table.Tr>
                  </Table.Thead>
                  <Table.Tbody>
                    {trials.map((trial) => {
                      const hyperparameters = trial.hyperparameters as Record<string, unknown> | null
                      return (
                        <Table.Tr key={trial.id} onClick={() => onOpenRun(trial.id)} style={{ cursor: 'pointer' }}>
                          <Table.Td>
                            <Group gap={6} wrap="nowrap">
                              {/* The row opens on click; this button is how a keyboard gets to the run. */}
                              <Anchor
                                component="button"
                                type="button"
                                size="sm"
                                fw={600}
                                c="inherit"
                                underline="never"
                                onClick={(e: React.MouseEvent) => {
                                  e.stopPropagation()
                                  onOpenRun(trial.id)
                                }}
                              >
                                {trial.name}
                              </Anchor>
                              {trial.id === bestTrialId && (
                                <TrophyIcon size={14} weight="fill" color="var(--mantine-color-yellow-6)" />
                              )}
                            </Group>
                          </Table.Td>
                          <Table.Td>
                            <StatusBadge value={trial.status} colorMap={STATUS_COLORS} size="sm" />
                          </Table.Td>
                          <Table.Td>{trialScore(trial) ? trialScore(trial)?.value.toFixed(3) : '—'}</Table.Td>
                          <Table.Td>
                            {trial.evaluation?.macroF1 != null ? trial.evaluation.macroF1.toFixed(3) : '—'}
                          </Table.Td>
                          <Table.Td>
                            <Text size="xs" c="dimmed" maw={280}>
                              {hyperparameters
                                ? Object.entries(hyperparameters)
                                    .map(([key, value]) => `${labelOf(key)}: ${formatHyperparamValue(key, value)}`)
                                    .join(' · ')
                                : '—'}
                            </Text>
                          </Table.Td>
                        </Table.Tr>
                      )
                    })}
                  </Table.Tbody>
                </Table>
              </Table.ScrollContainer>
            </Stack>
          )}
        </QueryBoundary>
      </Stack>
    </Card>
  )
}
