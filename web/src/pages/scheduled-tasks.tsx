import { useMutation, useQuery } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { useState } from "react";
import { toast } from "sonner";
import type { ScheduledTaskOut } from "@/client";
import { cancelScheduledTaskMutation, listScheduledTasksOptions } from "@/client/@tanstack/react-query.gen";
import { Empty, FilterBar, GroupSelect, Hint, OptionSelect, Pager, QueryState, useGroupName } from "@/components/common";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { fmtTime } from "@/lib/format";

const LIMIT = 50;

type Status = ScheduledTaskOut["status"];
type Mode = ScheduledTaskOut["mode"];

const STATUSES: Record<Status, { label: string; variant: "default" | "secondary" | "outline" | "destructive" }> = {
  pending: { label: "待执行", variant: "default" },
  running: { label: "执行中", variant: "secondary" },
  done: { label: "已完成", variant: "outline" },
  cancelled: { label: "已取消", variant: "outline" },
  expired: { label: "已过期", variant: "outline" },
  failed: { label: "失败", variant: "destructive" },
};

const MODES: Record<Mode, { label: string; variant: "default" | "secondary" | "outline" }> = {
  remind: { label: "提醒", variant: "outline" },
  followup: { label: "跟进", variant: "secondary" },
};

/** One-shot scheduled reminders and delayed AI follow-ups: pending queue (soonest first) and history. */
export function ScheduledTasks() {
  const [status, setStatus] = useState<Status | null>("pending");
  const [mode, setMode] = useState<Mode | null>(null);
  const [groupId, setGroupId] = useState<number | null>(null);
  const [offset, setOffset] = useState(0);
  const groupName = useGroupName();
  const list = useQuery({
    ...listScheduledTasksOptions({ query: { status, mode, group_id: groupId, limit: LIMIT, offset } }),
    refetchInterval: status === "pending" || status === "running" || status === null ? 15_000 : false,
  });
  const cancel = useMutation({
    ...cancelScheduledTaskMutation(),
    onSuccess: (t) => {
      toast.success(`已取消 T${t.id}`);
      void list.refetch();
    },
  });

  return (
    <div>
      <FilterBar>
        <OptionSelect
          className="w-32"
          aria-label="状态"
          value={status}
          onChange={(v) => {
            setStatus(v as Status | null);
            setOffset(0);
          }}
          noneLabel="全部状态"
          options={Object.entries(STATUSES).map(([value, s]) => ({ value, label: s.label }))}
        />
        <OptionSelect
          className="w-28"
          aria-label="类型"
          value={mode}
          onChange={(v) => {
            setMode(v as Mode | null);
            setOffset(0);
          }}
          noneLabel="全部类型"
          options={Object.entries(MODES).map(([value, m]) => ({ value, label: m.label }))}
        />
        <GroupSelect
          className="w-56"
          value={groupId}
          onChange={(v) => {
            setGroupId(v);
            setOffset(0);
          }}
        />
      </FilterBar>
      <QueryState isLoading={list.isLoading} error={list.error} />
      {list.data?.items.length === 0 && <Empty>{status === "pending" ? "当前队列里没有待执行的定时任务" : "没有符合条件的定时任务"}</Empty>}
      {!!list.data?.items.length && (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>编号</TableHead>
              <TableHead>预定触发</TableHead>
              <TableHead>群 / 发起人</TableHead>
              <TableHead>类型</TableHead>
              <TableHead>状态</TableHead>
              <TableHead>内容</TableHead>
              <TableHead>调用记录</TableHead>
              <TableHead className="w-20">操作</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {list.data.items.map((t) => {
              const s = STATUSES[t.status];
              const m = MODES[t.mode];
              const detail = t.error || (t.cancelled_by ? `由 ${t.cancelled_by} 取消` : null);
              return (
                <TableRow key={t.id}>
                  <TableCell className="font-mono text-xs whitespace-nowrap">T{t.id}</TableCell>
                  <TableCell className="text-xs whitespace-nowrap">
                    <div>{fmtTime(t.fire_at)}</div>
                    <div className="text-muted-foreground">建于 {fmtTime(t.created_at)}</div>
                  </TableCell>
                  <TableCell className="max-w-40 text-xs">
                    <div className="truncate">{t.group_id != null ? groupName(t.group_id) : "私聊"}</div>
                    <div className="font-mono text-muted-foreground">QQ {t.user_id}</div>
                  </TableCell>
                  <TableCell>
                    <Badge variant={m.variant}>{m.label}</Badge>
                  </TableCell>
                  <TableCell>
                    <Hint content={detail}>
                      <Badge variant={s.variant}>{s.label}</Badge>
                    </Hint>
                    {detail && <div className="mt-1 max-w-40 truncate text-xs text-muted-foreground">{detail}</div>}
                  </TableCell>
                  <TableCell className="max-w-md text-xs">
                    <div className="font-medium break-words">{t.title}</div>
                    {t.prompt && (
                      <Hint content={t.prompt}>
                        <div className="mt-0.5 line-clamp-2 text-muted-foreground">{t.prompt}</div>
                      </Hint>
                    )}
                  </TableCell>
                  <TableCell className="text-xs whitespace-nowrap">
                    <div className="flex flex-col gap-0.5">
                      {t.created_invocation_id && (
                        <Button variant="link" asChild className="h-auto justify-start p-0 text-xs font-normal">
                          <Link to="/invocations/$id" params={{ id: t.created_invocation_id }}>
                            创建调用
                          </Link>
                        </Button>
                      )}
                      {t.fired_invocation_id && (
                        <Button variant="link" asChild className="h-auto justify-start p-0 text-xs font-normal">
                          <Link to="/invocations/$id" params={{ id: t.fired_invocation_id }}>
                            执行调用
                          </Link>
                        </Button>
                      )}
                      {!t.created_invocation_id && !t.fired_invocation_id && (
                        <span className="text-muted-foreground">—</span>
                      )}
                    </div>
                  </TableCell>
                  <TableCell>
                    {t.status === "pending" ? (
                      <Button
                        size="sm"
                        variant="outline"
                        disabled={cancel.isPending}
                        onClick={() => cancel.mutate({ path: { task_id: t.id } })}
                      >
                        取消
                      </Button>
                    ) : (
                      <span className="text-xs text-muted-foreground">—</span>
                    )}
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      )}
      {list.data && <Pager total={list.data.total} limit={LIMIT} offset={offset} onChange={setOffset} />}
    </div>
  );
}
