/**
 * Renders a plugin's tunable parameters (a `ParamSpec[]`) as form inputs, without knowing
 * anything about the plugin itself. Backs both the augmentation op picker (Create Snapshot) and
 * the trainer backend hyperparameter form (Create Run / Create Sweep) — the same wire shape
 * (`GET /projects/:id/augmentations`, `GET /projects/:id/training-backends`) drives both.
 */

import { Group, Input, NumberInput, Select, Switch } from '@mantine/core'
import type { ParamSpec } from '@public/lib/api/generated/models'
import { useId, useState } from 'react'
import { LabelWithTip } from './InfoTip'

/**
 * A label above, then the control in a row as tall as a text input. Dropdowns and number boxes already have that
 * shape; a bare switch does not, so in a row of mixed fields it sat higher or lower than its neighbours. Going
 * through Mantine's own input wrapper keeps the label spacing identical to theirs.
 */
function ControlRow({
  id,
  spec,
  size,
  children,
}: {
  id: string
  spec: ParamSpec
  size: 'xs' | 'sm'
  children: React.ReactNode
}) {
  return (
    <Input.Wrapper id={id} size={size} label={<LabelWithTip label={spec.label} tip={spec.description} />}>
      <Group h={`var(--input-height-${size})`} gap="xs" wrap="nowrap" align="center">
        {children}
      </Group>
    </Input.Wrapper>
  )
}

export function ParamField({
  spec,
  value,
  onChange,
  size = 'xs',
  disabled,
  onInvalid,
}: {
  spec: ParamSpec
  value: unknown
  onChange: (value: unknown) => void
  size?: 'xs' | 'sm'
  /** Greys the field out, e.g. a setting that does not apply to what else is chosen. */
  disabled?: boolean
  /** Told whether what is typed is outside the allowed range, so a form can hold back its submit button. */
  onInvalid?: (invalid: boolean) => void
}) {
  const controlId = useId()
  // What is typed in a plain number field. A number outside the range is kept here, with an error, and is never
  // passed on: the field no longer snaps back to the old value without a word.
  const [typed, setTyped] = useState<number | string | null>(null)
  if (spec.type === 'bool') {
    return (
      <ControlRow id={controlId} spec={spec} size={size}>
        <Switch
          id={controlId}
          size={size}
          aria-label={spec.label}
          disabled={disabled}
          checked={Boolean(value)}
          onChange={(e) => onChange(e.currentTarget.checked)}
        />
      </ControlRow>
    )
  }
  if (spec.type === 'choice') {
    // A spec whose own declared default is null/unset (e.g. an optional "optimizer" knob)
    // means "let the backend decide" is a valid choice, so the field is clearable back to that;
    // one with a concrete default (an augmentation op's params are always initialized to theirs)
    // must always hold some value.
    const optional = spec.default == null
    return (
      <Select
        size={size}
        label={<LabelWithTip label={spec.label} tip={spec.description} />}
        disabled={disabled}
        data={spec.choices ?? []}
        value={value != null ? String(value) : null}
        placeholder={optional ? 'Default' : undefined}
        onChange={(v) => onChange(v)}
        allowDeselect={optional}
        clearable={optional}
      />
    )
  }
  if (spec.disabledValue != null) {
    // A number with an "off" state stored as one sentinel (an early-stopping patience of -1 means never): show a switch and
    // a number instead of making the user type the sentinel. What is sent is still the sentinel itself.
    const off = spec.disabledValue
    const isOff = value === off
    const lowest = Math.max(spec.min ?? off + 1, off + 1)
    const turnedOn = spec.default != null && spec.default !== off ? Number(spec.default) : lowest
    return (
      <ControlRow id={controlId} spec={spec} size={size}>
        <Switch
          id={controlId}
          size={size}
          aria-label={`${spec.label}: on or off`}
          disabled={disabled}
          checked={!isOff}
          onChange={(e) => onChange(e.currentTarget.checked ? turnedOn : off)}
        />
        <NumberInput
          size={size}
          style={{ flex: 1, minWidth: 0 }}
          aria-label={spec.label}
          value={!isOff && typeof value === 'number' ? value : ''}
          placeholder="Disabled"
          disabled={isOff || disabled}
          min={lowest}
          max={spec.max ?? undefined}
          step={spec.step ?? undefined}
          allowDecimal={spec.type === 'float'}
          decimalScale={spec.type === 'float' ? 6 : 0}
          clampBehavior="strict"
          onChange={(v) => typeof v === 'number' && onChange(v)}
        />
      </ControlRow>
    )
  }
  if (spec.default == null) {
    // Like an optional choice: a number with no declared default can be left unset, which means "use the
    // backend's own" (a random seed, say). A switch sets it; what is sent is the number, or null when unset.
    const isSet = typeof value === 'number'
    return (
      <ControlRow id={controlId} spec={spec} size={size}>
        <Switch
          id={controlId}
          size={size}
          aria-label={`${spec.label}: set a value, or use the default`}
          disabled={disabled}
          checked={isSet}
          onChange={(e) => onChange(e.currentTarget.checked ? (spec.min ?? 0) : null)}
        />
        <NumberInput
          size={size}
          style={{ flex: 1, minWidth: 0 }}
          aria-label={spec.label}
          value={isSet ? value : ''}
          placeholder="Default"
          disabled={!isSet || disabled}
          min={spec.min ?? undefined}
          max={spec.max ?? undefined}
          step={spec.step ?? undefined}
          allowDecimal={spec.type === 'float'}
          decimalScale={spec.type === 'float' ? 6 : 0}
          clampBehavior="strict"
          onChange={(v) => typeof v === 'number' && onChange(v)}
        />
      </ControlRow>
    )
  }
  const outOfRange =
    typeof typed === 'number' && ((spec.min != null && typed < spec.min) || (spec.max != null && typed > spec.max))
  const range = [spec.min != null && `at least ${spec.min}`, spec.max != null && `at most ${spec.max}`]
    .filter(Boolean)
    .join(' and ')
  return (
    <NumberInput
      size={size}
      label={<LabelWithTip label={spec.label} tip={spec.description} />}
      disabled={disabled}
      value={typed ?? (typeof value === 'number' ? value : '')}
      min={spec.min ?? undefined}
      max={spec.max ?? undefined}
      step={spec.step ?? undefined}
      allowDecimal={spec.type === 'float'}
      decimalScale={spec.type === 'float' ? 6 : 0}
      clampBehavior="none"
      error={outOfRange ? `Must be ${range}` : undefined}
      // Ignore the transient empty string while typing: only real, in-range numbers reach the request.
      onChange={(v) => {
        const bad = typeof v === 'number' && ((spec.min != null && v < spec.min) || (spec.max != null && v > spec.max))
        setTyped(bad ? v : null)
        onInvalid?.(bad)
        if (typeof v === 'number' && !bad) onChange(v)
      }}
    />
  )
}

/**
 * Splits parameters into the sections their `group` names, in order of first appearance. Parameters
 * without a group share one section titled `fallback`, placed where the first of them appears.
 */
export function groupParams(specs: ParamSpec[], fallback = 'Hyperparameters'): { group: string; specs: ParamSpec[] }[] {
  const sections = new Map<string, ParamSpec[]>()
  for (const spec of specs) {
    const key = spec.group || fallback
    sections.set(key, [...(sections.get(key) ?? []), spec])
  }
  return [...sections].map(([group, items]) => ({ group, specs: items }))
}

/** One `ParamField` per spec, laid out in a wrapping row. `values`/`onChange` are keyed by `spec.name`. */
export function ParamFields({
  specs,
  values,
  onChange,
}: {
  specs: ParamSpec[]
  values: Record<string, unknown>
  onChange: (name: string, value: unknown) => void
}) {
  if (specs.length === 0) return null
  return (
    <Group gap="sm" align="flex-end" wrap="wrap">
      {specs.map((spec) => (
        <ParamField key={spec.name} spec={spec} value={values[spec.name]} onChange={(v) => onChange(spec.name, v)} />
      ))}
    </Group>
  )
}
