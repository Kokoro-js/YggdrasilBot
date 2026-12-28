import { useMutation, useQuery } from "@tanstack/react-query";
import {
  ArrowRightIcon,
  EqualIcon,
  ListIcon,
  PencilIcon,
  PlusIcon,
  RefreshCwIcon,
  ServerIcon,
  SlidersHorizontalIcon,
  XIcon,
  ZapIcon,
} from "lucide-react";
import { useMemo, useState } from "react";
import { toast } from "sonner";
import {
  createProviderMutation,
  deleteProviderMutation,
  getModelTwinsOptions,
  getProviderBalanceQueryKey,
  listProvidersOptions,
  refreshProviderModelsMutation,
  setModelTwinsMutation,
  setProviderAliasesMutation,
  setProviderManualCapsMutation,
  testProviderMutation,
  updateProviderMutation,
} from "@/client/@tanstack/react-query.gen";
import { getProviderBalance } from "@/client/sdk.gen";
import type { ManualCaps, ProviderIn, ProviderOut, ProviderProbe, Twin } from "@/client/types.gen";
import { BALANCE_QUERY, BalanceView, balanceResult } from "@/components/balance";
import { CapSummary } from "@/components/model-caps";
import {
  ApiKeyField,
  ConfirmButton,
  Empty,
  Field,
  FormDialog,
  Hint,
  JsonObjectEditor,
  OptionSelect,
  PageHeader,
  PendingButton,
  QueryState,
} from "@/components/common";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Switch } from "@/components/ui/switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { queryClient } from "@/lib/api";
import { fmtTime } from "@/lib/format";

function probeToast(p: ProviderProbe) {
  if (p.ok) toast.success("连通", { description: `耗时 ${p.latency_ms}ms，${p.model_count ?? 0} 个模型` });
  else toast.error(p.status_code ? `连接失败（HTTP ${p.status_code}）` : "连接失败", { description: p.error ?? undefined });
}

export function ProvidersPage() {
  const providers = useQuery(listProvidersOptions());
  const [editing, setEditing] = useState<ProviderOut | "new" | null>(null);
  const [modelsOf, setModelsOf] = useState<number | null>(null);
  const modelsProvider = providers.data?.find((p) => p.id === modelsOf);
  const twins = useQuery(getModelTwinsOptions());
  const [twinsOpen, setTwinsOpen] = useState(false);
  const test = useMutation({ ...testProviderMutation(), meta: { readOnly: true }, onSuccess: probeToast });
  const refresh = useMutation({ ...refreshProviderModelsMutation(),
      onSuccess: (r) => {
        if (!r.probe.ok) return probeToast(r.probe);
        const withCaps = Object.keys(r.provider.model_caps).length;
        toast.success(`已拉取 ${r.probe.model_count} 个模型，${withCaps} 个匹配到能力信息`);
        if (r.catalog_error) toast.warning(r.catalog_error);
      },
    });
  const remove = useMutation({ ...deleteProviderMutation(), onSuccess: () => toast.success("已删除") });
  const addButton = (
    <Button onClick={() => setEditing("new")}>
      <PlusIcon data-icon="inline-start" /> 新增
    </Button>
  );

  return (
    <div>
      <PageHeader
        title="Providers"
        description="OpenAI 兼容的接口（new-api、TEI、llama.cpp…）。API key 加密存储，只显示末四位。"
        actions={
          <>
            <Button variant="outline" disabled={!twins.data} onClick={() => setTwinsOpen(true)}>
              <EqualIcon data-icon="inline-start" /> 等同模型
            </Button>
            {addButton}
          </>
        }
      />
      <QueryState isLoading={providers.isLoading} error={providers.error} />
      {providers.data?.length === 0 && (
        <Empty icon={<ServerIcon />} description="模型路由和向量空间都要先选一个 provider。" action={addButton}>
          还没有 provider
        </Empty>
      )}
      {!!providers.data?.length && (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>名称</TableHead>
              <TableHead>Base URL</TableHead>
              <TableHead>Key</TableHead>
              <TableHead>模型</TableHead>
              <TableHead>余额</TableHead>
              <TableHead>状态</TableHead>
              <TableHead className="text-right">操作</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {providers.data.map((p) => (
              <TableRow key={p.id}>
                <TableCell className="font-medium">
                  {p.name}
                  {p.api_format !== "openai" && (
                    <Badge variant="secondary" className="ml-2">
                      {p.api_format}
                    </Badge>
                  )}
                </TableCell>
                <TableCell className="font-mono text-xs">{p.base_url}</TableCell>
                <TableCell className="font-mono text-xs">{p.api_key_masked ?? "—"}</TableCell>
                <TableCell>
                  <Hint content={modelsHint(p)}>
                    <Button variant="link" size="sm" className="h-auto p-0" onClick={() => setModelsOf(p.id)}>
                      {p.models.length} 个
                    </Button>
                  </Hint>
                </TableCell>
                <TableCell>
                  <BalanceCell provider={p} />
                </TableCell>
                <TableCell>{p.enabled ? <Badge>启用</Badge> : <Badge variant="outline">停用</Badge>}</TableCell>
                <TableCell>
                  <div className="flex justify-end gap-1.5">
                    <PendingButton
                      size="sm"
                      variant="outline"
                      pending={test.isPending && test.variables?.path.provider_id === p.id}
                      disabled={test.isPending}
                      onClick={() => test.mutate({ path: { provider_id: p.id } })}
                    >
                      {!(test.isPending && test.variables?.path.provider_id === p.id) && (
                        <ZapIcon data-icon="inline-start" />
                      )}
                      测试
                    </PendingButton>
                    <PendingButton
                      size="sm"
                      variant="outline"
                      pending={refresh.isPending && refresh.variables?.path.provider_id === p.id}
                      disabled={refresh.isPending}
                      onClick={() => refresh.mutate({ path: { provider_id: p.id } })}
                    >
                      {!(refresh.isPending && refresh.variables?.path.provider_id === p.id) && (
                        <RefreshCwIcon data-icon="inline-start" />
                      )}
                      拉取模型
                    </PendingButton>
                    <Button size="sm" variant="outline" onClick={() => setModelsOf(p.id)}>
                      <ListIcon data-icon="inline-start" /> 模型与别名
                    </Button>
                    <Button size="sm" variant="outline" onClick={() => setEditing(p)}>
                      <PencilIcon data-icon="inline-start" /> 编辑
                    </Button>
                    <ConfirmButton
                      title={`删除 ${p.name}？`}
                      description="仍被模型路由或向量空间引用时无法删除。"
                      onConfirm={() => remove.mutate({ path: { provider_id: p.id } })}
                    >
                      删除
                    </ConfirmButton>
                  </div>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      {editing && <ProviderDialog provider={editing === "new" ? null : editing} onClose={() => setEditing(null)} />}
      {modelsProvider && <ModelsDialog provider={modelsProvider} onClose={() => setModelsOf(null)} />}
      {twinsOpen && twins.data && <TwinsDialog twins={twins.data.twins} onClose={() => setTwinsOpen(false)} />}
    </div>
  );
}

type ApiFormat = NonNullable<ProviderIn["api_format"]>;

const API_FORMATS: { value: ApiFormat; label: string }[] = [
  { value: "openai", label: "OpenAI（/chat/completions）" },
  { value: "openai_responses", label: "OpenAI Responses（/responses）" },
  { value: "anthropic", label: "Anthropic（/messages）" },
];

function parseApiFormat(v: string | null | undefined): ApiFormat {
  return v === "openai_responses" || v === "anthropic" ? v : "openai";
}

function ProviderDialog({ provider, onClose }: { provider: ProviderOut | null; onClose: () => void }) {
  const [form, setForm] = useState<ProviderIn>({
    name: provider?.name ?? "",
    base_url: provider?.base_url ?? "",
    api_key: "",
    clear_api_key: false,
    balance_key: "",
    clear_balance_key: false,
    headers: provider?.headers ?? {},
    enabled: provider?.enabled ?? true,
    api_format: parseApiFormat(provider?.api_format),
  });
  const [headersValid, setHeadersValid] = useState(true);
  const create = useMutation({ ...createProviderMutation(), onSuccess: onClose });
  const update = useMutation({
    ...updateProviderMutation(),
    onSuccess: (_data, vars) => {
      if (vars.path?.provider_id != null) {
        void queryClient.invalidateQueries({
          queryKey: getProviderBalanceQueryKey({ path: { provider_id: vars.path.provider_id } }),
        });
      }
      onClose();
    },
  });
  const submit = () => {
    const body = { ...form, api_key: form.api_key || null, balance_key: form.balance_key || null };
    if (provider) update.mutate({ path: { provider_id: provider.id }, body });
    else create.mutate({ body });
  };
  return (
    <FormDialog
      open
      onOpenChange={(o) => !o && onClose()}
      title={provider ? `编辑 ${provider.name}` : "新增 provider"}
      description="OpenAI 兼容的接口地址和凭据；保存后可以在列表里测试连通、拉取模型。"
      onSubmit={submit}
      pending={create.isPending || update.isPending}
      submitDisabled={!form.name || !form.base_url || !headersValid}
    >
      <Field label="名称">
        <Input required value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} />
      </Field>
      <Field label="Base URL" hint="包含 /v1，例如 https://api.example.com/v1">
        <Input required value={form.base_url} onChange={(e) => setForm({ ...form, base_url: e.target.value })} />
      </Field>
      <Field
        label="接口格式"
        hint="对话任务使用的协议：OpenAI Chat Completions（通用兼容）、OpenAI Responses（推荐用于 GPT-5/6 推理+工具）、Anthropic"
      >
        <OptionSelect
          value={form.api_format ?? "openai"}
          onChange={(v) => setForm({ ...form, api_format: parseApiFormat(v) })}
          options={API_FORMATS}
        />
      </Field>
      <ApiKeyField
        masked={provider?.api_key_masked}
        value={form.api_key ?? ""}
        clear={!!form.clear_api_key}
        emptyHint="可留空（本地服务）"
        onChange={(patch) => setForm({ ...form, ...patch })}
      />
      <ApiKeyField
        label="余额查询 key（可选）"
        clearLabel="清除已存储的余额查询 key"
        masked={provider?.balance_key_masked}
        value={form.balance_key ?? ""}
        clear={!!form.clear_balance_key}
        emptyHint="只用于查询余额，可留空"
        note="OpenRouter 填管理 key（management key）显示账户余额；不填则显示 API key 自身的额度与用量"
        onChange={({ api_key, clear_api_key }) =>
          setForm({
            ...form,
            ...(api_key !== undefined && { balance_key: api_key }),
            ...(clear_api_key !== undefined && { clear_balance_key: clear_api_key }),
          })
        }
      />
      <Field label="额外请求头" hint='JSON 对象，例如 {"X-Foo": "bar"}'>
        <JsonObjectEditor
          rows={3}
          value={form.headers}
          onValidityChange={setHeadersValid}
          onChange={(v) => setForm({ ...form, headers: v as Record<string, string> })}
        />
      </Field>
      <Field label="启用" orientation="horizontal">
        <Switch checked={form.enabled} onCheckedChange={(c) => setForm({ ...form, enabled: c })} />
      </Field>
    </FormDialog>
  );
}

/** Lazily fetched balance of one provider (disabled providers are not queried). */
function BalanceCell({ provider }: { provider: ProviderOut }) {
  const path = { provider_id: provider.id };
  const balance = useQuery({
    queryKey: getProviderBalanceQueryKey({ path }),
    queryFn: ({ signal }) => balanceResult(getProviderBalance({ path, signal })),
    enabled: provider.enabled,
    ...BALANCE_QUERY,
  });
  return <BalanceView query={balance} enabled={provider.enabled} />;
}

// Model ids shown in the list's hover hint; the dialog has the full, searchable list.
const HINT_EXAMPLES = 5;
// Rows the models dialog renders at once (OpenRouter lists 500+ models); searching narrows the rest.
const MAX_ROWS = 100;

function modelsHint(p: ProviderOut): string {
  const more = p.models.length > HINT_EXAMPLES ? `\n…共 ${p.models.length} 个，点开查看全部` : "";
  return `${p.models.slice(0, HINT_EXAMPLES).join("\n")}${more}\n\n更新于 ${fmtTime(p.models_fetched_at)}`;
}

/** Models the capability catalog leaves out, each by the listed model it goes by; one list for every provider. */
function TwinsDialog({ twins, onClose }: { twins: Twin[]; onClose: () => void }) {
  const [rows, setRows] = useState<Twin[]>(twins);
  const save = useMutation({
    ...setModelTwinsMutation(),
    onSuccess: (r) => {
      if (r.catalog_error) toast.warning(`已保存，但${r.catalog_error}；各 provider 下次拉取模型时才会按新的算`);
      else toast.success("已保存，所有 provider 的模型能力已按新的重新计算");
      onClose();
    },
  });
  const edit = (i: number, patch: Partial<Twin>) => setRows(rows.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  return (
    <FormDialog
      open
      onOpenChange={(o) => !o && onClose()}
      title="等同模型"
      description="models.dev 还没收录的模型，按一个已收录的模型算能力，对所有 provider 生效。左边填模型名里的一段，右边填已收录的模型名里对应的那一段：单个模型写 claude-opus-5-6 → claude-opus-5-5，整个系列写 claude-mythos- → claude-fable-。models.dev 收录之后自动改用它自己的条目。"
      onSubmit={() => save.mutate({ body: { twins: rows } })}
      pending={save.isPending}
      submitDisabled={rows.some((r) => !r.model.trim() || !r.same_as.trim())}
      className="sm:max-w-2xl"
    >
      {rows.map((r, i) => (
        <div key={i} className="flex items-center gap-2">
          <Input
            aria-label={`第 ${i + 1} 条：没收录的模型`}
            placeholder="claude-opus-5-6"
            className="font-mono text-xs"
            value={r.model}
            onChange={(e) => edit(i, { model: e.target.value })}
          />
          <ArrowRightIcon className="size-4 shrink-0 text-muted-foreground" />
          <Input
            aria-label={`第 ${i + 1} 条：按哪个模型算`}
            placeholder="claude-opus-5-5"
            className="font-mono text-xs"
            value={r.same_as}
            onChange={(e) => edit(i, { same_as: e.target.value })}
          />
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            aria-label={`删除第 ${i + 1} 条`}
            onClick={() => setRows(rows.filter((_, j) => j !== i))}
          >
            <XIcon />
          </Button>
        </div>
      ))}
      {!rows.length && <p className="text-sm text-muted-foreground">没有等同模型：只按 models.dev 自己的条目匹配。</p>}
      <Button
        type="button"
        variant="outline"
        className="w-fit"
        onClick={() => setRows([...rows, { model: "", same_as: "" }])}
      >
        <PlusIcon data-icon="inline-start" /> 添加一条
      </Button>
    </FormDialog>
  );
}

const CAP_FLAGS = [
  ["vision", "看图"],
  ["pdf", "PDF"],
  ["tools", "工具"],
  ["reasoning", "推理"],
  ["image_output", "出图"],
] as const;

/** What the editor opens with: the model's capabilities as they stand (typed in or matched), or nothing ticked. */
function startingCaps(provider: ProviderOut, model: string): ManualCaps {
  const c = provider.model_caps[model];
  return {
    vision: !!c?.vision,
    pdf: !!c?.pdf,
    tools: !!c?.tools,
    reasoning: !!c?.reasoning,
    image_output: !!c?.image_output,
    context: c?.context ?? null,
    output: c?.output ?? null,
  };
}

function tokens(e: { target: HTMLInputElement }): number | null {
  const n = e.target.valueAsNumber;
  return Number.isFinite(n) && n >= 1 ? Math.floor(n) : null;
}

/** Type in one model's capabilities (they win over its alias and both catalogs), or go back to the automatic match. */
function ManualCapsButton({ provider, model }: { provider: ProviderOut; model: string }) {
  const typed = model in provider.manual_caps;
  const [open, setOpen] = useState(false);
  const [form, setForm] = useState<ManualCaps>(() => startingCaps(provider, model));
  const save = useMutation({
    ...setProviderManualCapsMutation(),
    onSuccess: (r, vars) => {
      setOpen(false);
      if (r.catalog_error) toast.warning(r.catalog_error);
      else toast.success(vars.body.caps ? "已保存手动填写的能力" : "已恢复自动匹配");
    },
  });
  const put = (caps: ManualCaps | null) => save.mutate({ path: { provider_id: provider.id }, body: { model, caps } });
  return (
    <Popover
      // Modal so it works inside FormDialog, like the model picker.
      modal
      open={open}
      onOpenChange={(o) => {
        setOpen(o);
        if (o) setForm(startingCaps(provider, model));
      }}
    >
      <PopoverTrigger asChild>
        <Button type="button" size="sm" variant={typed ? "secondary" : "ghost"} aria-label={`手动填写 ${model} 的能力`}>
          <SlidersHorizontalIcon data-icon="inline-start" /> {typed ? "已手填" : "手填"}
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="grid w-80 gap-3">
        <p className="text-xs text-muted-foreground">
          保存后这个模型只按这里填的算，不再看别名、等同模型和 models.dev，直到恢复自动。
        </p>
        <div className="flex flex-wrap gap-x-4 gap-y-2">
          {CAP_FLAGS.map(([key, label]) => (
            <label key={key} className="flex items-center gap-1.5 text-sm">
              <Checkbox checked={!!form[key]} onCheckedChange={(c) => setForm({ ...form, [key]: c === true })} />
              {label}
            </label>
          ))}
        </div>
        <div className="grid grid-cols-2 gap-2">
          <Field label="上下文（token）">
            <Input
              type="number"
              min={1}
              placeholder="未知"
              value={form.context ?? ""}
              onChange={(e) => setForm({ ...form, context: tokens(e) })}
            />
          </Field>
          <Field label="最大输出（token）">
            <Input
              type="number"
              min={1}
              placeholder="未知"
              value={form.output ?? ""}
              onChange={(e) => setForm({ ...form, output: tokens(e) })}
            />
          </Field>
        </div>
        <div className="flex justify-end gap-2">
          {typed && (
            <Button type="button" size="sm" variant="outline" disabled={save.isPending} onClick={() => put(null)}>
              恢复自动
            </Button>
          )}
          <PendingButton type="button" size="sm" pending={save.isPending} onClick={() => put(form)}>
            保存
          </PendingButton>
        </div>
      </PopoverContent>
    </Popover>
  );
}

/**
 * Per-model capabilities (typed in, or from models.dev or the provider's own /models) and aliases for ids the
 * automatic match misses.
 */
function ModelsDialog({ provider, onClose }: { provider: ProviderOut; onClose: () => void }) {
  const [aliases, setAliases] = useState<Record<string, string>>(provider.model_aliases);
  const [extra, setExtra] = useState("");
  const [search, setSearch] = useState("");
  const ids = useMemo(
    () => [...new Set([...provider.models, ...Object.keys(aliases), ...Object.keys(provider.manual_caps)])].sort(),
    [provider.models, aliases, provider.manual_caps],
  );
  const query = search.trim().toLowerCase();
  // By id only: matching the aliases would drop a row while its alias is being edited.
  const matched = useMemo(() => (query ? ids.filter((m) => m.toLowerCase().includes(query)) : ids), [ids, query]);
  const rows = matched.slice(0, MAX_ROWS);
  const save = useMutation({
    ...setProviderAliasesMutation(),
    onSuccess: (r) => {
      if (r.catalog_error) toast.warning(r.catalog_error);
      else if (r.unmatched?.length) toast.warning(`这些别名在 models.dev 里找不到：${r.unmatched.join("、")}`);
      else toast.success("已保存别名并更新能力信息");
    },
  });
  const extraName = extra.trim();
  const canAdd = !!extraName && !ids.includes(extraName);
  const addExtra = () => {
    if (!canAdd) return;
    setAliases({ ...aliases, [extraName]: "" });
    setExtra("");
  };
  return (
    <FormDialog
      open
      onOpenChange={(o) => !o && onClose()}
      title={`${provider.name} 的模型能力`}
      description="能力信息来自 models.dev，模型名去掉网关前缀后自动匹配（cvp/claude-sonnet-5-5 按 claude-sonnet-5-5 匹配）；OpenRouter 这类在 /models 里自带能力的 provider 直接用上游信息。匹配不上或匹配错了，就填别名（优先于两者），例如 anthropic/claude-sonnet-5-5。models.dev 还没收录的模型，在 Providers 页的「等同模型」里指定按哪个模型算，或者在这里逐项手填（手填的优先于其他所有来源，保存即生效）。"
      onSubmit={() => save.mutate({ path: { provider_id: provider.id }, body: { aliases } })}
      pending={save.isPending}
      submitLabel="保存别名"
      className="sm:max-w-4xl"
    >
      {ids.length > 0 && (
        <Input
          aria-label="搜索模型"
          placeholder={`搜索 ${ids.length} 个模型`}
          className="font-mono text-xs"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          onKeyDown={(e) => {
            // Enter only filters here instead of submitting the aliases.
            if (e.key === "Enter") e.preventDefault();
          }}
        />
      )}
      {ids.length ? (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>模型</TableHead>
              <TableHead>能力</TableHead>
              <TableHead className="w-64">别名（models.dev id）</TableHead>
              <TableHead className="w-24">手动</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((m) => (
              <TableRow key={m}>
                <TableCell className="font-mono text-xs">{m}</TableCell>
                <TableCell>
                  <CapSummary caps={provider.model_caps[m]} showId />
                </TableCell>
                <TableCell>
                  <Input
                    aria-label={`${m} 的别名`}
                    className="h-8 font-mono text-xs"
                    value={aliases[m] ?? ""}
                    placeholder="自动匹配"
                    onChange={(e) => setAliases({ ...aliases, [m]: e.target.value })}
                  />
                </TableCell>
                <TableCell>
                  <ManualCapsButton provider={provider} model={m} />
                </TableCell>
              </TableRow>
            ))}
            {!rows.length && (
              <TableRow>
                <TableCell colSpan={4} className="text-center text-muted-foreground">
                  没有匹配「{search.trim()}」的模型
                </TableCell>
              </TableRow>
            )}
          </TableBody>
        </Table>
      ) : (
        <Empty description="先在列表里拉取模型，或在下面添加路由里手填的模型名。">还没有模型</Empty>
      )}
      {matched.length > rows.length && (
        <p className="text-xs text-muted-foreground">
          只显示前 {rows.length} 个，还有 {matched.length - rows.length} 个，输入以筛选
        </p>
      )}
      <div className="flex items-end gap-2">
        <Field label="添加不在列表里的模型（路由里手填的）" className="flex-1">
          <Input
            className="font-mono text-xs"
            value={extra}
            onChange={(e) => setExtra(e.target.value)}
            onKeyDown={(e) => {
              // Enter adds the row here instead of submitting the aliases.
              if (e.key === "Enter") {
                e.preventDefault();
                addExtra();
              }
            }}
          />
        </Field>
        <Button type="button" variant="outline" disabled={!canAdd} onClick={addExtra}>
          <PlusIcon data-icon="inline-start" /> 添加
        </Button>
      </div>
    </FormDialog>
  );
}
