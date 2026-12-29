import { useQuery } from "@tanstack/react-query";
import { Link, useNavigate } from "@tanstack/react-router";
import { type ComponentProps, useState } from "react";
import { listCallersOptions, listInvocationsOptions } from "@/client/@tanstack/react-query.gen";
import type { StatusGroup } from "@/client/types.gen";
import {
  Empty,
  ExternalLink,
  FilterBar,
  GroupSelect,
  Hint,
  OptionSelect,
  PageHeader,
  Pager,
  PersonSelect,
  QueryState,
  useDebounced,
  useGroupName,
} from "@/components/common";
import { fmtMs } from "@/components/transcript";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { fmtTime } from "@/lib/format";
import { ScheduledTasks } from "@/pages/scheduled-tasks";
import { StickerDrops } from "@/pages/sticker-drops";

const GROUPS: Record<StatusGroup, string> = {
  running: "运行中",
  answered: "已完成",
  silent: "未回复",
  blocked: "被拦下",
  failed: "失败",
  cancelled: "已取消",
};
// The statuses of one group (``_GROUPS`` of the API) share a color.
const STATUS: Record<string, { label: string; variant: ComponentProps<typeof Badge>["variant"] }> = {
  running: { label: "运行中", variant: "secondary" },
  ok: { label: "已回复", variant: "default" },
  reply: { label: "已回复", variant: "default" },
  done: { label: "已操作", variant: "default" },
  silent: { label: "选择不回", variant: "outline" },
  handoff: { label: "转给答疑", variant: "outline" },
  blocked_input: { label: "请求被拦", variant: "warning" },
  review: { label: "待审核", variant: "warning" },
  rejected: { label: "审核没过", variant: "warning" },
  ratelimited: { label: "限流", variant: "warning" },
  failed: { label: "出错", variant: "destructive" },
  dropped: { label: "QQ 没发出", variant: "destructive" },
  cancelled: { label: "已取消", variant: "outline" },
};
const HANDLERS = ["chat", "tldr", "linkcard", "ops", "report", "followup"];
const LIMIT = 50;

export const statusLabel = (status: string) => STATUS[status]?.label ?? status;

export function StatusBadge({ status }: { status: string }) {
  return <Badge variant={STATUS[status]?.variant ?? "outline"}>{statusLabel(status)}</Badge>;
}

export function InvocationsPage() {
  return (
    <div>
      <PageHeader
        title="调用记录"
        description="每次触发的完整记录：点开看完整对话，trace 链接打开 Grafana Tempo。表情包页签是每次挑表情包的判断，定时任务页签可查看排队中与历史的提醒/跟进。"
      />
      <Tabs defaultValue="runs">
        <TabsList>
          <TabsTrigger value="runs">对话与指令</TabsTrigger>
          <TabsTrigger value="scheduled">定时任务</TabsTrigger>
          <TabsTrigger value="stickers">表情包</TabsTrigger>
        </TabsList>
        <TabsContent value="runs">
          <Runs />
        </TabsContent>
        <TabsContent value="scheduled">
          <ScheduledTasks />
        </TabsContent>
        <TabsContent value="stickers">
          <StickerDrops />
        </TabsContent>
      </Tabs>
    </div>
  );
}

function Runs() {
  const [q, setQ] = useState("");
  const query = useDebounced(q);
  const [groupId, setGroupId] = useState<number | null>(null);
  const [userId, setUserId] = useState<number | null>(null);
  const [handler, setHandler] = useState<string | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);
  const navigate = useNavigate();
  const list = useQuery(
    listInvocationsOptions({
      query: {
        q: query || null,
        group_id: groupId,
        user_id: userId,
        handler,
        status: status as StatusGroup | null,
        limit: LIMIT,
        offset,
      },
    }),
  );
  const callers = useQuery(listCallersOptions());
  const groupName = useGroupName();
  // Every filter change starts from the first page.
  const filter =
    <T,>(set: (v: T) => void) =>
    (v: T) => {
      set(v);
      setOffset(0);
    };
  return (
    <div>
      <FilterBar>
        <Input
          className="w-64"
          aria-label="搜索调用"
          placeholder="搜索请求内容"
          value={q}
          onChange={(e) => filter(setQ)(e.target.value)}
        />
        <GroupSelect className="w-56" value={groupId} onChange={filter(setGroupId)} />
        <PersonSelect
          className="w-48"
          aria-label="调用者"
          allLabel="全部调用者"
          people={callers.data}
          value={userId}
          onChange={filter(setUserId)}
        />
        <OptionSelect
          className="w-44"
          aria-label="handler"
          value={handler}
          onChange={filter(setHandler)}
          noneLabel="全部 handler"
          options={HANDLERS.map((h) => ({ value: h, label: h }))}
        />
        <OptionSelect
          className="w-40"
          aria-label="状态"
          value={status}
          onChange={filter(setStatus)}
          noneLabel="全部状态"
          options={Object.entries(GROUPS).map(([value, label]) => ({ value, label }))}
        />
      </FilterBar>
      <QueryState isLoading={list.isLoading} error={list.error} />
      {list.data?.items.length === 0 && <Empty>没有符合条件的调用</Empty>}
      {!!list.data?.items.length && (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>时间</TableHead>
              <TableHead>群</TableHead>
              <TableHead>用户</TableHead>
              <TableHead>handler</TableHead>
              <TableHead>状态</TableHead>
              <TableHead>请求</TableHead>
              <TableHead className="text-right">输入 tokens</TableHead>
              <TableHead className="text-right">输出 tokens</TableHead>
              <TableHead>耗时</TableHead>
              <TableHead>trace</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {list.data.items.map((i) => (
              <TableRow
                key={i.id}
                className="cursor-pointer"
                onClick={(e) => {
                  // Links in the row (the detail link, trace) handle their own clicks.
                  if (!(e.target as HTMLElement).closest("a")) {
                    void navigate({ to: "/invocations/$id", params: { id: i.id } });
                  }
                }}
              >
                <TableCell className="text-xs whitespace-nowrap">
                  <Link to="/invocations/$id" params={{ id: i.id }} className="underline-offset-4 hover:underline">
                    {fmtTime(i.created_at)}
                  </Link>
                </TableCell>
                <TableCell className="max-w-36 truncate text-xs">{i.group_id != null ? groupName(i.group_id) : "私聊"}</TableCell>
                <TableCell className="max-w-32 text-xs">
                  <Hint content={i.user_name ? `${i.user_name}（${i.user_id}）` : null}>
                    <div className="truncate">{i.user_name || <span className="font-mono">{i.user_id}</span>}</div>
                  </Hint>
                </TableCell>
                <TableCell className="font-mono text-xs">{i.handler}</TableCell>
                <TableCell>
                  <StatusBadge status={i.status} />
                </TableCell>
                <TableCell className="max-w-xs text-sm">
                  <Hint content={i.request_text}>
                    <div className="truncate">{i.request_text}</div>
                  </Hint>
                </TableCell>
                <TableCell className="text-right text-xs tabular-nums">{i.tokens_in}</TableCell>
                <TableCell className="text-right text-xs tabular-nums">{i.tokens_out}</TableCell>
                <TableCell className="text-xs">{i.duration_ms != null ? fmtMs(i.duration_ms) : "—"}</TableCell>
                <TableCell className="text-xs">
                  {i.trace_url ? <ExternalLink href={i.trace_url}>打开</ExternalLink> : <span className="text-muted-foreground">—</span>}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      {list.data && <Pager total={list.data.total} limit={LIMIT} offset={offset} onChange={setOffset} />}
    </div>
  );
}
