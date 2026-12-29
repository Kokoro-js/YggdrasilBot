import { PlusIcon, Trash2Icon } from "lucide-react";
import { useState } from "react";
import { Field, JsonEditor, MultiToggle, NumberInput, OptionSelect, TagInput } from "@/components/common";
import { Button } from "@/components/ui/button";
import { FieldDescription, FieldLegend, FieldSet } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { isPlainObject, stableJson } from "@/lib/format";

/** The subset of JSON Schema that pydantic emits for yggdrasil.core.settings.Settings. */
export type JsonSchema = {
  type?: string | string[];
  title?: string;
  description?: string;
  default?: unknown;
  properties?: Record<string, JsonSchema>;
  additionalProperties?: JsonSchema | boolean;
  format?: string;
  items?: JsonSchema;
  enum?: unknown[];
  const?: unknown;
  $ref?: string;
  $defs?: Record<string, JsonSchema>;
  anyOf?: JsonSchema[];
  allOf?: JsonSchema[];
  minimum?: number;
  maximum?: number;
};

export const SECTION_LABELS: Record<string, string> = {
  persona: "人设",
  interaction: "交互",
  moderation: "风险打分审核",
  input_filter: "输入过滤",
  ratelimit: "限流与预算",
  context: "上下文",
  tools: "工具",
  memory: "记忆整理",
  privacy: "隐私",
  ops: "管理助手",
  events: "事件处理",
  sticker_drop: "随机表情包",
  gallery: "群图片",
};

/** Inline $ref / single allOf, and unwrap Optional (anyOf with null). */
export function resolveSchema(schema: JsonSchema, root: JsonSchema): JsonSchema {
  let s = schema;
  for (let i = 0; i < 8; i++) {
    if (s.$ref) {
      const { $ref, ...rest } = s;
      const target = root.$defs?.[$ref.replace("#/$defs/", "")] ?? {};
      s = { ...target, ...rest };
    } else if (s.allOf?.length === 1) {
      const { allOf, ...rest } = s;
      s = { ...allOf[0], ...rest };
    } else if (s.anyOf) {
      const nonNull = s.anyOf.filter((v) => v.type !== "null");
      if (nonNull.length !== 1) return s;
      const { anyOf: _, ...rest } = s;
      s = { ...nonNull[0], ...rest };
    } else {
      return s;
    }
  }
  return s;
}

export function getAt(obj: unknown, path: string[]): unknown {
  let cur = obj;
  for (const key of path) {
    if (!isPlainObject(cur)) return undefined;
    cur = cur[key];
  }
  return cur;
}

export function setAt(obj: Record<string, unknown>, path: string[], value: unknown): Record<string, unknown> {
  const [head, ...rest] = path;
  if (rest.length === 0) return { ...obj, [head]: value };
  const child = isPlainObject(obj[head]) ? (obj[head] as Record<string, unknown>) : {};
  return { ...obj, [head]: setAt(child, rest, value) };
}

/** Remove a leaf and prune objects left empty. */
export function unsetAt(obj: Record<string, unknown>, path: string[]): Record<string, unknown> {
  const [head, ...rest] = path;
  const out = { ...obj };
  if (rest.length === 0 || !isPlainObject(out[head])) {
    delete out[head];
    return out;
  }
  const child = unsetAt(out[head] as Record<string, unknown>, rest);
  if (Object.keys(child).length) out[head] = child;
  else delete out[head];
  return out;
}

/** Fields under `value` that differ from `base` (nested BaseModel sections diffed recursively; map fields with
 * `additionalProperties` compared wholesale so deleting default entries persists — M34), or undefined if equal. */
export function sparseDiff(value: unknown, base: unknown, schema?: JsonSchema, root?: JsonSchema): unknown {
  if (isPlainObject(value) && isPlainObject(base)) {
    const resolved = schema && root ? resolveSchema(schema, root) : undefined;
    if (resolved && !resolved.properties) {
      return stableJson(value) === stableJson(base) ? undefined : value;
    }
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) {
      const d = sparseDiff(v, base[k], resolved?.properties?.[k], root);
      if (d !== undefined) out[k] = d;
    }
    return Object.keys(out).length ? out : undefined;
  }
  return stableJson(value) === stableJson(base) ? undefined : value;
}

export type Leaf = { path: string[]; schema: JsonSchema };

/** Every editable leaf: anything that is not an object with fixed properties. */
export function leafPaths(schema: JsonSchema, root: JsonSchema, prefix: string[] = []): Leaf[] {
  const s = resolveSchema(schema, root);
  if (!s.properties) return [{ path: prefix, schema: s }];
  return Object.entries(s.properties).flatMap(([k, child]) => leafPaths(child, root, [...prefix, k]));
}

/** Leaf paths present in a sparse document, following the schema's object structure. */
export function presentLeaves(doc: unknown, schema: JsonSchema, root: JsonSchema, prefix: string[] = []): Leaf[] {
  const s = resolveSchema(schema, root);
  if (!s.properties || !isPlainObject(doc)) return [{ path: prefix, schema: s }];
  return Object.keys(doc).flatMap((k) =>
    s.properties![k] ? presentLeaves(doc[k], s.properties![k], root, [...prefix, k]) : [{ path: [...prefix, k], schema: {} }],
  );
}

function typeOf(s: JsonSchema): string | undefined {
  return Array.isArray(s.type) ? s.type.find((t) => t !== "null") : s.type;
}

export function SchemaInput({
  id,
  schema,
  root,
  value,
  onChange,
}: {
  id?: string;
  schema: JsonSchema;
  root: JsonSchema;
  value: unknown;
  onChange: (v: unknown) => void;
}) {
  const s = resolveSchema(schema, root);
  const type = typeOf(s);
  if (s.enum) {
    return (
      <OptionSelect
        id={id}
        value={value == null ? null : String(value)}
        onChange={(v) => onChange(v)}
        options={s.enum.map((e) => ({ value: String(e), label: String(e) }))}
      />
    );
  }
  if (type === "boolean") {
    return <Switch id={id} checked={Boolean(value)} onCheckedChange={onChange} />;
  }
  if (type === "integer" || type === "number") {
    return (
      <NumberInput
        id={id}
        className="max-w-48"
        step={type === "integer" ? 1 : "any"}
        value={typeof value === "number" ? value : null}
        onChange={(v) => v !== null && onChange(v)}
      />
    );
  }
  if (type === "string") {
    return <Input id={id} value={typeof value === "string" ? value : ""} onChange={(e) => onChange(e.target.value)} />;
  }
  if (type === "array" && s.items) {
    const items = resolveSchema(s.items, root);
    const list = Array.isArray(value) ? value.map(String) : [];
    if (items.enum) return <MultiToggle id={id} options={items.enum.map(String)} value={list} onChange={onChange} />;
    if (typeOf(items) === "string") {
      return <TagInput id={id} value={list} onChange={onChange} regex={items.format === "regex"} />;
    }
    if (typeOf(items) === "integer") {
      return (
        <TagInput
          id={id}
          value={list}
          placeholder="输入数字后回车添加"
          onChange={(v) => onChange(v.filter((t) => /^-?\d+$/.test(t)).map(Number))}
        />
      );
    }
  }
  if (type === "object" && typeof s.additionalProperties === "object") {
    return <MapEditor schema={s.additionalProperties} root={root} value={value} onChange={onChange} />;
  }
  return <JsonEditor id={id} value={value} onChange={onChange} rows={4} />;
}

function MapEditor({
  schema,
  root,
  value,
  onChange,
}: {
  schema: JsonSchema;
  root: JsonSchema;
  value: unknown;
  onChange: (v: unknown) => void;
}) {
  const map = isPlainObject(value) ? value : {};
  const [newKey, setNewKey] = useState("");
  const itemSchema = resolveSchema(schema, root);
  const add = () => {
    const k = newKey.trim();
    if (!k || k in map) return;
    onChange({ ...map, [k]: defaultsOf(itemSchema, root) });
    setNewKey("");
  };
  return (
    <div className="grid gap-3">
      {Object.entries(map).map(([k, v]) => (
        <div key={k} role="group" aria-label={k} className="rounded-lg border p-3">
          <div className="mb-2 flex items-center justify-between">
            <span className="font-mono text-sm">{k}</span>
            <Button
              size="icon-sm"
              variant="ghost"
              aria-label={`删除 ${k}`}
              onClick={() => {
                const { [k]: _, ...rest } = map;
                onChange(rest);
              }}
            >
              <Trash2Icon />
            </Button>
          </div>
          <SchemaObject schema={itemSchema} root={root} value={v} onChange={(nv) => onChange({ ...map, [k]: nv })} />
        </div>
      ))}
      <div className="flex gap-2">
        <Input
          aria-label="新键名"
          placeholder="新键名"
          value={newKey}
          onChange={(e) => setNewKey(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              add();
            }
          }}
          className="max-w-72"
        />
        <Button size="sm" variant="outline" onClick={add}>
          <PlusIcon data-icon="inline-start" /> 添加
        </Button>
      </div>
    </div>
  );
}

function defaultsOf(schema: JsonSchema, root: JsonSchema): unknown {
  const s = resolveSchema(schema, root);
  if (s.default !== undefined) return s.default;
  if (s.properties) return Object.fromEntries(Object.entries(s.properties).map(([k, v]) => [k, defaultsOf(v, root)]));
  return null;
}

/**
 * Renders an object schema. Nested objects, maps and multi-choice lists become a FieldSet (the legend names the
 * group); every other value is a Field whose label is linked to its input (Switch rows are horizontal).
 */
export function SchemaObject({
  schema,
  root,
  value,
  onChange,
}: {
  schema: JsonSchema;
  root: JsonSchema;
  value: unknown;
  onChange: (v: unknown) => void;
}) {
  const s = resolveSchema(schema, root);
  const obj = isPlainObject(value) ? value : {};
  if (!s.properties) return <SchemaInput schema={s} root={root} value={value} onChange={onChange} />;
  return (
    <div className="grid gap-4">
      {Object.entries(s.properties).map(([key, child]) => {
        const cs = resolveSchema(child, root);
        const type = typeOf(cs);
        const set = (nv: unknown) => onChange({ ...obj, [key]: nv });
        if (cs.properties) {
          return (
            <FieldSet key={key} className="gap-3 rounded-lg border p-3">
              <FieldLegend variant="label" className="px-1 font-mono text-xs">
                {key}
              </FieldLegend>
              {cs.description && <FieldDescription>{cs.description}</FieldDescription>}
              <SchemaObject schema={cs} root={root} value={obj[key]} onChange={set} />
            </FieldSet>
          );
        }
        const grouped =
          (type === "object" && typeof cs.additionalProperties === "object") ||
          (type === "array" && !!cs.items && !!resolveSchema(cs.items, root).enum);
        if (grouped) {
          return (
            <FieldSet key={key} className="gap-2">
              <FieldLegend variant="label" className="mb-0 font-mono text-xs">
                {key}
              </FieldLegend>
              {cs.description && <FieldDescription>{cs.description}</FieldDescription>}
              <SchemaInput schema={cs} root={root} value={obj[key]} onChange={set} />
            </FieldSet>
          );
        }
        return (
          <Field
            key={key}
            label={<span className="font-mono text-xs">{key}</span>}
            hint={cs.description}
            orientation={type === "boolean" ? "horizontal" : "vertical"}
          >
            <SchemaInput schema={cs} root={root} value={obj[key]} onChange={set} />
          </Field>
        );
      })}
    </div>
  );
}
