import { useMutation, useQuery } from "@tanstack/react-query";
import { endOfDay, startOfDay } from "date-fns";
import {
  ArchiveIcon,
  ArchiveRestoreIcon,
  CircleStopIcon,
  LockIcon,
  LockOpenIcon,
  PencilIcon,
  PlusIcon,
} from "lucide-react";
import { type ReactNode, useState } from "react";
import type { DateRange } from "react-day-picker";
import { toast } from "sonner";
import {
  archiveSmallTopicsMutation,
  archiveTopicMutation,
  closeOpenTopicsMutation,
  closeTopicMutation,
  createGlossaryTermMutation,
  deleteGlossaryTermMutation,
  deleteProfileFactMutation,
  deleteProfileMutation,
  getProfileOptions,
  listDigestsOptions,
  listGlossaryOptions,
  listPipelinesOptions,
  listProfilesOptions,
  listTopicParticipantsOptions,
  listTopicsOptions,
  lockGlossaryTermMutation,
  restoreProfileFactMutation,
  updateGlossaryTermMutation,
} from "@/client/@tanstack/react-query.gen";
import type { GlossaryIn, GlossaryOut } from "@/client/types.gen";
import {
  ConfirmButton,
  DateRangePicker,
  DetailDialog,
  Empty,
  Field,
  FormDialog,
  GroupSelect,
  Hint,
  Meta,
  NumberInput,
  OptionSelect,
  PageHeader,
  Pager,
  PersonSelect,
  Pre,
  QueryState,
  SectionHeader,
  TagInput,
  useDebounced,
  useGroupName,
} from "@/components/common";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { fmtTime } from "@/lib/format";
import { cn } from "@/lib/utils";

export function MemoryPage() {
  const [groupId, setGroupId] = useState<number | null>(null);
  // One group choice shared by the tabs; each tab puts it in its own filter row, after its search box.
  const group = <GroupSelect className="w-56" value={groupId} onChange={setGroupId} />;
  return (
    <div>
      <PageHeader title="记忆" description="话题时间线、每日摘要、黑话词典、用户画像和整理流水线的水位。" />
      <Tabs defaultValue="topics">
        <TabsList>
          <TabsTrigger value="topics">话题</TabsTrigger>
          <TabsTrigger value="digests">每日摘要</TabsTrigger>
          <TabsTrigger value="glossary">黑话词典</TabsTrigger>
          <TabsTrigger value="profiles">画像</TabsTrigger>
          <TabsTrigger value="pipelines">流水线</TabsTrigger>
        </TabsList>
        <TabsContent value="topics">
          <Topics groupId={groupId} group={group} />
        </TabsContent>
        <TabsContent value="digests">
          <Digests groupId={groupId} group={group} />
        </TabsContent>
        <TabsContent value="glossary">
          <Glossary groupId={groupId} group={group} />
        </TabsContent>
        <TabsContent value="profiles">
          <Profiles groupId={groupId} group={group} />
        </TabsContent>
        <TabsContent value="pipelines">
          <Pipelines />
        </TabsContent>
      </Tabs>
    </div>
  );
}

const TOPIC_STATUS = [
  { value: "open", label: "进行中" },
  { value: "closed", label: "已结束" },
  { value: "archived", label: "已归档" },
];

type TopicFilters = {
  status: string | null;
  q: string;
  user_id: number | null;
  min_messages: number | null;
  max_messages: number | null;
  min_participants: number | null;
  max_participants: number | null;
};

const NO_FILTERS: TopicFilters = {
  status: null,
  q: "",
  user_id: null,
  min_messages: null,
  max_messages: null,
  min_participants: null,
  max_participants: null,
};

type TabProps = { groupId: number | null; group: ReactNode };

function Topics({ groupId, group }: TabProps) {
  const groupName = useGroupName();
  const [range, setRange] = useState<DateRange | undefined>();
  const [filters, setFilters] = useState<TopicFilters>(NO_FILTERS);
  const [offset, setOffset] = useState(0);
  const q = useDebounced(filters.q);
  const limit = 30;
  const topics = useQuery(
    listTopicsOptions({
      query: {
        ...filters,
        status: filters.status as "open" | "closed" | "archived" | null,
        q: q.trim() || null,
        group_id: groupId,
        since: range?.from ? startOfDay(range.from).toISOString() : null,
        until: range?.from ? endOfDay(range.to ?? range.from).toISOString() : null,
        limit,
        offset,
      },
    }),
  );
  const participants = useQuery(listTopicParticipantsOptions({ query: { group_id: groupId } }));
  const archive = useMutation(archiveTopicMutation());
  const archiveSmall = useMutation({
    ...archiveSmallTopicsMutation(),
    onSuccess: (r) => toast.success(`归档了 ${r.archived} 个话题`),
  });
  const close = useMutation(closeTopicMutation());
  const closeOpen = useMutation({
    ...closeOpenTopicsMutation(),
    onSuccess: (r) => toast.success(`结束了 ${r.closed} 个话题`),
  });
  const set = (patch: Partial<TopicFilters>) => {
    setFilters({ ...filters, ...patch });
    setOffset(0);
  };
  return (
    <div className="grid gap-4">
      <div className="flex flex-wrap items-center gap-2">
        <Input
          aria-label="搜索话题"
          className="w-64"
          placeholder="搜索标题、摘要、关键词"
          value={filters.q}
          onChange={(e) => set({ q: e.target.value })}
        />
        {group}
        <DateRangePicker
          value={range}
          onChange={(v) => {
            setRange(v);
            setOffset(0);
          }}
        />
        <OptionSelect
          aria-label="状态"
          className="w-28"
          value={filters.status}
          onChange={(status) => set({ status })}
          options={TOPIC_STATUS}
          noneLabel="全部状态"
        />
        <PersonSelect
          aria-label="参与人"
          className="w-48"
          allLabel="全部参与人"
          people={participants.data}
          value={filters.user_id}
          onChange={(user_id) => set({ user_id })}
        />
        <div className="flex items-center gap-1.5 text-sm text-muted-foreground">
          消息数
          <NumberInput
            aria-label="最少消息数"
            className="w-20"
            placeholder="最少"
            value={filters.min_messages}
            onChange={(v) => set({ min_messages: v })}
          />
          至
          <NumberInput
            aria-label="最多消息数"
            className="w-20"
            placeholder="最多"
            value={filters.max_messages}
            onChange={(v) => set({ max_messages: v })}
          />
        </div>
        <div className="flex items-center gap-1.5 text-sm text-muted-foreground">
          人数
          <NumberInput
            aria-label="最少人数"
            className="w-20"
            placeholder="最少"
            value={filters.min_participants}
            onChange={(v) => set({ min_participants: v })}
          />
          至
          <NumberInput
            aria-label="最多人数"
            className="w-20"
            placeholder="最多"
            value={filters.max_participants}
            onChange={(v) => set({ max_participants: v })}
          />
        </div>
        <Button variant="ghost" onClick={() => set(NO_FILTERS)}>
          清空筛选
        </Button>
        <div className="ml-auto flex gap-2">
          <Hint content={groupId === null ? "先选择群" : null}>
            <span>
              {groupId === null ? (
                <Button variant="outline" disabled>
                  <CircleStopIcon data-icon="inline-start" /> 结束进行中话题
                </Button>
              ) : (
                <ConfirmButton
                  variant="outline"
                  size="default"
                  title={`结束群 ${groupId} 全部进行中的话题？`}
                  description="这些话题立刻结束，不再出现在请求的「进行中的话题」里，历史搜索仍能搜到。之后的聊天会开成新的话题。"
                  onConfirm={() => closeOpen.mutate({ body: { group_id: groupId } })}
                >
                  <CircleStopIcon data-icon="inline-start" /> 结束进行中话题
                </ConfirmButton>
              )}
            </span>
          </Hint>
          <Hint content={groupId === null ? "先选择群" : null}>
            <span>
              {groupId === null ? (
                <Button variant="outline" disabled>
                  <ArchiveIcon data-icon="inline-start" /> 按阈值归档
                </Button>
              ) : (
                <ConfirmButton
                  variant="outline"
                  size="default"
                  title={`按当前阈值整理群 ${groupId} 的已结束话题？`}
                  description="消息数和参与人数都低于阈值（设置中的 memory.topic_archive_below_*），或整理任务算出的权重低于 memory.topic_archive_below_weight 的已结束话题会被归档，agent 搜不到，这里仍可查看。手动恢复过的话题也会再次归档。"
                  onConfirm={() => archiveSmall.mutate({ body: { group_id: groupId } })}
                >
                  <ArchiveIcon data-icon="inline-start" /> 按阈值归档
                </ConfirmButton>
              )}
            </span>
          </Hint>
        </div>
      </div>
      <QueryState isLoading={topics.isLoading} error={topics.error} />
      {topics.data?.items.length === 0 && <Empty />}
      <ol className="relative grid gap-4 border-l pl-6">
        {topics.data?.items.map((t) => (
          <li key={t.id} className="relative flex items-start gap-4">
            <span
              className={cn(
                "absolute top-1.5 -left-[1.85rem] size-3 rounded-full border-2 border-background",
                t.status === "archived" ? "bg-muted-foreground/40" : "bg-primary",
              )}
            />
            <div className={cn("min-w-0 flex-1", t.status === "archived" && "text-muted-foreground")}>
              <Meta
                items={[
                  <>
                    <time dateTime={t.start_at}>{fmtTime(t.start_at)}</time> 至{" "}
                    <time dateTime={t.end_at}>{fmtTime(t.end_at)}</time>
                  </>,
                  groupId === null && groupName(t.group_id),
                  `${t.msg_count} 条消息`,
                  <Hint
                    content={t.participants
                      .map((u, i) => (t.participant_names[i] ? `${t.participant_names[i]}（${u}）` : String(u)))
                      .join("、")}
                  >
                    <span>{t.participants.length} 人参与</span>
                  </Hint>,
                  t.importance !== null && (
                    <Hint content={t.importance_reason}>
                      <span className="inline-flex gap-x-3">
                        <span>重要度 {t.importance}</span>
                        <span>权重 {t.weight?.toFixed(1)}</span>
                      </span>
                    </Hint>
                  ),
                ]}
              />
              <div className="flex flex-wrap items-center gap-x-2 gap-y-1 font-medium">
                {t.title}
                {t.status === "open" && <Badge variant="outline">进行中</Badge>}
                {t.status === "archived" && (
                  <>
                    <Badge variant="outline" className="border-dashed text-muted-foreground">
                      <ArchiveIcon /> 已归档
                    </Badge>
                    <span className="text-xs font-normal text-muted-foreground">agent 不可见</span>
                  </>
                )}
                {t.dirty && <Badge variant="destructive">待重算</Badge>}
              </div>
              <p className="text-sm whitespace-pre-wrap">{t.summary}</p>
              {!!t.keywords.length && (
                <p className="mt-1 text-xs text-muted-foreground">关键词：{t.keywords.join("、")}</p>
              )}
            </div>
            <div className="flex shrink-0 gap-2">
              {t.status === "open" && (
                <Hint content="不再作为进行中的话题进入请求，历史搜索仍能搜到">
                  <Button
                    size="sm"
                    variant="outline"
                    disabled={close.isPending}
                    onClick={() => close.mutate({ path: { topic_id: t.id } })}
                  >
                    <CircleStopIcon data-icon="inline-start" /> 结束
                  </Button>
                </Hint>
              )}
              <Button
                size="sm"
                variant={t.status === "archived" ? "default" : "outline"}
                disabled={archive.isPending}
                onClick={() =>
                  archive.mutate({ path: { topic_id: t.id }, body: { archived: t.status !== "archived" } })
                }
              >
                {t.status === "archived" ? <ArchiveRestoreIcon data-icon="inline-start" /> : <ArchiveIcon data-icon="inline-start" />}
                {t.status === "archived" ? "恢复" : "归档"}
              </Button>
            </div>
          </li>
        ))}
      </ol>
      {topics.data && <Pager total={topics.data.total} limit={limit} offset={offset} onChange={setOffset} />}
    </div>
  );
}

function Digests({ groupId, group }: TabProps) {
  const groupName = useGroupName();
  const [offset, setOffset] = useState(0);
  const limit = 14;
  const digests = useQuery(listDigestsOptions({ query: { group_id: groupId, limit, offset } }));
  return (
    <div className="grid gap-4">
      <div className="flex flex-wrap items-center gap-2">{group}</div>
      <QueryState isLoading={digests.isLoading} error={digests.error} />
      {digests.data?.items.length === 0 && <Empty />}
      {digests.data?.items.map((d) => (
        <Card key={d.id}>
          <CardHeader>
            <CardTitle className="text-base">
              {d.day}
              {groupId === null && <span className="ml-2 text-sm font-normal text-muted-foreground">{groupName(d.group_id)}</span>}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm whitespace-pre-wrap">{d.summary}</CardContent>
        </Card>
      ))}
      {digests.data && <Pager total={digests.data.total} limit={limit} offset={offset} onChange={setOffset} />}
    </div>
  );
}

function Glossary({ groupId, group }: TabProps) {
  const groupName = useGroupName();
  const [q, setQ] = useState("");
  const debouncedQ = useDebounced(q);
  const [offset, setOffset] = useState(0);
  const limit = 50;
  const terms = useQuery(
    listGlossaryOptions({
      query: { group_id: groupId, q: debouncedQ || null, limit, offset },
    }),
  );
  const lock = useMutation(lockGlossaryTermMutation());
  const remove = useMutation({
    ...deleteGlossaryTermMutation(),
    onSuccess: () => toast.success("已删除"),
  });
  const [editing, setEditing] = useState<GlossaryOut | "new" | null>(null);
  return (
    <div className="grid gap-4">
      <div className="flex flex-wrap items-center gap-2">
        <Input
          className="w-64"
          placeholder="搜索词条或释义"
          aria-label="搜索词条"
          value={q}
          onChange={(e) => {
            setQ(e.target.value);
            setOffset(0);
          }}
        />
        {group}
        {/* span: a disabled button gets no pointer events, so the hint needs a wrapper */}
        <Hint content={groupId === null ? "先选择群" : null}>
          <span>
            <Button onClick={() => setEditing("new")} disabled={groupId === null}>
              <PlusIcon data-icon="inline-start" /> 新增词条
            </Button>
          </span>
        </Hint>
      </div>
      <QueryState isLoading={terms.isLoading} error={terms.error} />
      {terms.data?.items.length === 0 && <Empty />}
      {!!terms.data?.items.length && (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>词条</TableHead>
              <TableHead>释义</TableHead>
              <TableHead>命中</TableHead>
              <TableHead>来源</TableHead>
              <TableHead className="text-right">操作</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {terms.data.items.map((t) => (
              <TableRow key={t.id}>
                <TableCell>
                  <div className="font-medium">{t.term}</div>
                  {!!t.aliases.length && <div className="text-xs text-muted-foreground">{t.aliases.join("、")}</div>}
                  {groupId === null && <div className="text-xs text-muted-foreground">{groupName(t.group_id)}</div>}
                </TableCell>
                <TableCell className="max-w-xl text-sm whitespace-pre-wrap">{t.definition}</TableCell>
                <TableCell>
                  {t.hits}
                  <div className="text-xs text-muted-foreground">置信 {t.confidence.toFixed(2)}</div>
                </TableCell>
                <TableCell>
                  <Badge variant={t.source === "admin" ? "default" : "outline"}>{t.source}</Badge>
                  {t.locked && <LockIcon className="ml-1 inline size-3.5" aria-label="已锁定" />}
                </TableCell>
                <TableCell>
                  <div className="flex justify-end gap-1.5">
                    <Button size="sm" variant="outline" onClick={() => setEditing(t)}>
                      <PencilIcon data-icon="inline-start" /> 编辑
                    </Button>
                    <Button
                      size="sm"
                      variant="outline"
                      onClick={() =>
                        lock.mutate({
                          path: { term_id: t.id },
                          body: { locked: !t.locked },
                        })
                      }
                    >
                      {t.locked ? <LockOpenIcon data-icon="inline-start" /> : <LockIcon data-icon="inline-start" />}{" "}
                      {t.locked ? "解锁" : "锁定"}
                    </Button>
                    <ConfirmButton
                      title={`删除「${t.term}」？`}
                      onConfirm={() => remove.mutate({ path: { term_id: t.id } })}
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
      {terms.data && <Pager total={terms.data.total} limit={limit} offset={offset} onChange={setOffset} />}
      {editing && (
        <GlossaryDialog
          term={editing === "new" ? null : editing}
          groupId={editing === "new" ? (groupId ?? 0) : editing.group_id}
          onClose={() => setEditing(null)}
        />
      )}
    </div>
  );
}

function GlossaryDialog({
  term,
  groupId,
  onClose,
}: {
  term: GlossaryOut | null;
  groupId: number;
  onClose: () => void;
}) {
  const [form, setForm] = useState<GlossaryIn>({
    group_id: groupId,
    term: term?.term ?? "",
    aliases: term?.aliases ?? [],
    definition: term?.definition ?? "",
  });
  const create = useMutation({
    ...createGlossaryTermMutation(),
    onSuccess: onClose,
  });
  const update = useMutation({
    ...updateGlossaryTermMutation(),
    onSuccess: onClose,
  });
  return (
    <FormDialog
      open
      onOpenChange={(o) => !o && onClose()}
      title={term ? `编辑「${term.term}」` : `新增词条（群 ${groupId}）`}
      description="管理员编辑的词条会被锁定，整理流水线不再覆盖。"
      pending={create.isPending || update.isPending}
      submitDisabled={!form.term.trim() || !form.definition.trim()}
      onSubmit={() =>
        term ? update.mutate({ path: { term_id: term.id }, body: form }) : create.mutate({ body: form })
      }
    >
      <Field label="词条">
        <Input required value={form.term} onChange={(e) => setForm({ ...form, term: e.target.value })} />
      </Field>
      <Field label="别名">
        <TagInput value={form.aliases ?? []} onChange={(aliases) => setForm({ ...form, aliases })} />
      </Field>
      <Field label="释义">
        <Textarea
          rows={5}
          required
          value={form.definition}
          onChange={(e) => setForm({ ...form, definition: e.target.value })}
        />
      </Field>
    </FormDialog>
  );
}

function Profiles({ groupId, group }: TabProps) {
  const groupName = useGroupName();
  const [q, setQ] = useState("");
  const debouncedQ = useDebounced(q);
  const [offset, setOffset] = useState(0);
  const limit = 50;
  const profiles = useQuery(
    listProfilesOptions({
      query: { group_id: groupId, q: debouncedQ || null, limit, offset },
    }),
  );
  const [selected, setSelected] = useState<{
    group_id: number;
    user_id: number;
  } | null>(null);
  const remove = useMutation({
    ...deleteProfileMutation(),
    onSuccess: () => {
      toast.success("已删除画像");
      setSelected(null);
    },
  });
  return (
    <div className="grid gap-4">
      <div className="flex flex-wrap items-center gap-2">
        <Input
          className="w-72"
          placeholder="搜索昵称、曾用名、QQ 号或摘要"
          aria-label="搜索画像"
          value={q}
          onChange={(e) => {
            setQ(e.target.value);
            setOffset(0);
          }}
        />
        {group}
      </div>
      <QueryState isLoading={profiles.isLoading} error={profiles.error} />
      {profiles.data?.items.length === 0 && <Empty />}
      {!!profiles.data?.items.length && (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>用户</TableHead>
              <TableHead>摘要</TableHead>
              <TableHead>兴趣</TableHead>
              <TableHead>更新</TableHead>
              <TableHead className="text-right">操作</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {profiles.data.items.map((p) => (
              <TableRow key={`${p.group_id}:${p.user_id}`}>
                <TableCell>
                  <div className="font-medium">{p.display_name || p.user_id}</div>
                  {p.display_name && <div className="font-mono text-xs text-muted-foreground">{p.user_id}</div>}
                  {!!p.former_names.length && (
                    <Hint content={p.former_names.join("、")}>
                      <div className="max-w-48 truncate text-xs text-muted-foreground">
                        曾用名 {p.former_names.join("、")}
                      </div>
                    </Hint>
                  )}
                  {groupId === null && <div className="text-xs text-muted-foreground">{groupName(p.group_id)}</div>}
                  {p.opted_out && <Badge variant="outline">已退出记忆</Badge>}
                </TableCell>
                {/* TableCell defaults to nowrap; long profile text must wrap and stay short (full text in 查看). */}
                <TableCell className="min-w-80 max-w-xl text-sm whitespace-normal">
                  <div className="line-clamp-3">{p.summary}</div>
                </TableCell>
                <TableCell className="min-w-40 max-w-xs text-xs whitespace-normal">
                  <div className="line-clamp-3">{p.interests.join("、")}</div>
                </TableCell>
                <TableCell className="text-xs">{fmtTime(p.updated_at)}</TableCell>
                <TableCell>
                  <div className="flex justify-end gap-1.5">
                    <Button
                      size="sm"
                      variant="outline"
                      onClick={() =>
                        setSelected({
                          group_id: p.group_id,
                          user_id: p.user_id,
                        })
                      }
                    >
                      查看
                    </Button>
                    <ConfirmButton
                      title={`删除 ${p.display_name || p.user_id} 的画像？`}
                      description="同时删除画像下的全部事实。"
                      onConfirm={() =>
                        remove.mutate({
                          path: { group_id: p.group_id, user_id: p.user_id },
                        })
                      }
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
      {profiles.data && <Pager total={profiles.data.total} limit={limit} offset={offset} onChange={setOffset} />}
      {selected && <ProfileDialog {...selected} onClose={() => setSelected(null)} />}
    </div>
  );
}

const ARCHIVE_REASON: Record<string, string> = {
  low: "重要度低",
  duplicate: "与另一条重复",
  cap: "超出每人上限",
  outdated: "被新消息推翻",
  manual: "有人要求拿掉",
};

function ProfileDialog({ group_id, user_id, onClose }: { group_id: number; user_id: number; onClose: () => void }) {
  const groupName = useGroupName();
  const profile = useQuery(getProfileOptions({ path: { group_id, user_id } }));
  const removeFact = useMutation({ ...deleteProfileFactMutation(), onSuccess: () => toast.success("已删除") });
  const restoreFact = useMutation({ ...restoreProfileFactMutation(), onSuccess: () => toast.success("已恢复") });
  const [showArchived, setShowArchived] = useState(false);
  const p = profile.data;
  const archived = p?.facts.filter((f) => f.archived_at !== null).length ?? 0;
  const facts = p?.facts.filter((f) => showArchived || f.archived_at === null) ?? [];
  return (
    <DetailDialog
      open
      onOpenChange={(o) => !o && onClose()}
      title={p?.display_name || String(user_id)}
      description={
        <span className="inline-flex flex-wrap gap-x-3">
          <span>{groupName(group_id)}</span>
          <span>
            QQ <span className="font-mono">{user_id}</span>
          </span>
          {!!p?.former_names.length && <span>曾用名 {p.former_names.join("、")}</span>}
        </span>
      }
    >
      <QueryState isLoading={profile.isLoading} error={profile.error} />
      {p && (
        <div className="grid gap-3 text-sm">
          <p className="whitespace-pre-wrap">{p.summary || "（无摘要）"}</p>
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
            <dt className="text-muted-foreground">兴趣</dt>
            <dd>{p.interests.join("、") || "—"}</dd>
            <dt className="text-muted-foreground">特点</dt>
            <dd>{p.traits.join("、") || "—"}</dd>
          </dl>
          <SectionHeader
            level={3}
            title="事实"
            description="按权重排序；get_profile 给 agent 看权重（含时间衰减）最高的 10 条有效事实。归档的事实 agent 和画像更新都看不到，恢复后整理任务不再归档它。"
            actions={
              archived > 0 && (
                <Button size="xs" variant="ghost" onClick={() => setShowArchived(!showArchived)}>
                  {showArchived ? "隐藏已归档" : `显示已归档（${archived}）`}
                </Button>
              )
            }
          />
          {facts.length === 0 && <Empty>{archived > 0 ? "有效事实都已归档" : "没有记录事实"}</Empty>}
          {facts.length > 0 && (
            <ScrollArea viewportClassName="max-h-80">
              <div className="grid gap-1.5">
                {facts.map((f) => (
                  <div
                    key={f.id}
                    className={cn(
                      "flex items-start justify-between gap-2 rounded-md border px-3 py-2",
                      f.archived_at !== null && "border-dashed text-muted-foreground",
                    )}
                  >
                    <div>
                      {f.fact}
                      <Meta
                        className="mt-0.5"
                        items={[
                          <time dateTime={f.created_at}>{fmtTime(f.created_at)}</time>,
                          f.importance !== null && `重要度 ${f.importance}`,
                          f.importance !== null && `权重 ${f.weight?.toFixed(1)}`,
                          f.archived_at !== null && (
                            <span className="inline-flex items-center gap-1.5">
                              <Badge variant="outline" className="border-dashed text-muted-foreground">
                                <ArchiveIcon /> 已归档
                              </Badge>
                              {ARCHIVE_REASON[f.archive_reason ?? ""] ?? "其他原因"}
                            </span>
                          ),
                          f.locked && (
                            <Hint content="管理员恢复过，或有人要求记下、改写过：整理任务不再归档它">
                              <Badge variant="outline">
                                <LockIcon /> 已锁定
                              </Badge>
                            </Hint>
                          ),
                        ]}
                      />
                    </div>
                    <div className="flex shrink-0 gap-1">
                      {f.archived_at !== null && (
                        <Button
                          size="xs"
                          variant="outline"
                          disabled={restoreFact.isPending}
                          onClick={() => restoreFact.mutate({ path: { group_id, user_id, fact_id: f.id } })}
                        >
                          <ArchiveRestoreIcon data-icon="inline-start" /> 恢复
                        </Button>
                      )}
                      <ConfirmButton
                        size="xs"
                        variant="ghost"
                        title="删除这条事实？"
                        description={f.fact}
                        disabled={removeFact.isPending}
                        onConfirm={() => removeFact.mutate({ path: { group_id, user_id, fact_id: f.id } })}
                      >
                        删除
                      </ConfirmButton>
                    </div>
                  </div>
                ))}
              </div>
            </ScrollArea>
          )}
        </div>
      )}
    </DetailDialog>
  );
}

function Pipelines() {
  const pipelines = useQuery(listPipelinesOptions());
  return (
    <div className="grid gap-4">
      <QueryState isLoading={pipelines.isLoading} error={pipelines.error} />
      {pipelines.data?.length === 0 && <Empty>流水线还没有运行过</Empty>}
      {!!pipelines.data?.length && (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>流水线</TableHead>
              <TableHead>群</TableHead>
              <TableHead>水位（消息 id）</TableHead>
              <TableHead>积压</TableHead>
              <TableHead>状态</TableHead>
              <TableHead>更新</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {pipelines.data.map((p) => (
              <TableRow key={`${p.pipeline}:${p.group_id}`}>
                <TableCell className="font-mono">{p.pipeline}</TableCell>
                <TableCell className="font-mono">{p.group_id}</TableCell>
                <TableCell className="font-mono">{p.last_msg_id}</TableCell>
                <TableCell>{p.backlog >= 10000 ? "10000 以上" : p.backlog}</TableCell>
                <TableCell>
                  {Object.keys(p.state).length ? <Pre value={p.state} className="max-h-32" /> : "—"}
                </TableCell>
                <TableCell className="text-xs">{fmtTime(p.updated_at)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </div>
  );
}
