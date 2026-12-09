import { useMutation, useQuery } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { useState } from "react";
import { toast } from "sonner";
import { handleFeedbackMutation, listFeedbackOptions } from "@/client/@tanstack/react-query.gen";
import type { FeedbackOut } from "@/client/types.gen";
import {
  Empty,
  FilterBar,
  FormDialog,
  GroupSelect,
  Meta,
  OptionSelect,
  PageHeader,
  Pager,
  QueryState,
  useGroupName,
} from "@/components/common";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Textarea } from "@/components/ui/textarea";
import { fmtTime } from "@/lib/format";

type Status = "unverified" | "open" | "done" | "invalid";
type Closed = "done" | "invalid";
type Kind = "bug" | "answer" | "wish" | "praise" | "other";
const STATUS_LABELS: Record<Status, string> = { open: "未处理", unverified: "待核实", done: "已处理", invalid: "无效" };
/** What closing a remark as each status is called, and what its note is for. */
const CLOSING: Record<Closed, { action: string; hint: string }> = {
  done: { action: "标记已处理", hint: "备注可以不填：写怎么处理的，或者为什么不处理。" },
  invalid: { action: "标为无效", hint: "不是对 bot 的反馈（模型误记、测试、玩笑）。备注可以不填。" },
};
/** How a row of each status may be closed. A row to check first is either a remark after all, or not one. */
const CLOSABLE: Record<Status, readonly Closed[]> = { open: ["done", "invalid"], unverified: ["invalid"], done: [], invalid: [] };
const KIND_LABELS: Record<Kind, string> = { bug: "故障", answer: "回答", wish: "建议", praise: "表扬", other: "其他" };
const LIMIT = 20;

export function FeedbackPage() {
  const [status, setStatus] = useState<Status | null>("open");
  const [kind, setKind] = useState<Kind | null>(null);
  const [groupId, setGroupId] = useState<number | null>(null);
  const [offset, setOffset] = useState(0);
  const feedback = useQuery(listFeedbackOptions({ query: { status, kind, group_id: groupId, limit: LIMIT, offset } }));
  const handle = useMutation({
    ...handleFeedbackMutation(),
    onSuccess: (f) => toast.success(`F${f.id} ${STATUS_LABELS[f.status as Status] ?? f.status}`),
  });
  const [closing, setClosing] = useState<{ item: FeedbackOut; as: Closed } | null>(null);
  const [note, setNote] = useState("");
  const groupName = useGroupName();

  return (
    <div>
      <PageHeader
        title="反馈"
        description="群友对 bot 本身的意见：模型在对话里听到时用 record_feedback 记下，同时私聊通知超级用户。原话在请求者说过的话里找不到的记为“待核实”，不通知。"
      />
      <FilterBar>
        <GroupSelect
          className="w-56"
          value={groupId}
          onChange={(v) => {
            setGroupId(v);
            setOffset(0);
          }}
        />
        <OptionSelect
          className="w-32"
          aria-label="类型"
          value={kind}
          onChange={(v) => {
            setKind(v as Kind | null);
            setOffset(0);
          }}
          noneLabel="全部类型"
          options={Object.entries(KIND_LABELS).map(([value, label]) => ({ value, label }))}
        />
        <OptionSelect
          className="w-32"
          aria-label="状态"
          value={status}
          onChange={(v) => {
            setStatus(v as Status | null);
            setOffset(0);
          }}
          noneLabel="全部"
          options={Object.entries(STATUS_LABELS).map(([value, label]) => ({ value, label }))}
        />
      </FilterBar>
      <QueryState isLoading={feedback.isLoading} error={feedback.error} />
      {feedback.data?.items.length === 0 && <Empty>没有反馈</Empty>}
      <div className="grid gap-4">
        {feedback.data?.items.map((f) => (
          <Card key={f.id}>
            <CardHeader>
              <CardTitle className="flex flex-wrap items-center gap-2 text-base">
                <span className="font-mono">F{f.id}</span>
                <Badge variant="secondary">{KIND_LABELS[f.kind as Kind] ?? f.kind}</Badge>
                <Badge variant={f.status === "open" ? "default" : "outline"}>
                  {STATUS_LABELS[f.status as Status] ?? f.status}
                </Badge>
                <span className="ml-auto flex flex-wrap gap-x-4 text-sm font-normal">
                  {f.about_invocation_id != null && (
                    <Button variant="link" asChild className="h-auto p-0 text-sm font-normal">
                      <Link to="/invocations/$id" params={{ id: f.about_invocation_id }}>
                        被评价的回答
                      </Link>
                    </Button>
                  )}
                  {f.invocation_id != null && (
                    <Button variant="link" asChild className="h-auto p-0 text-sm font-normal">
                      <Link to="/invocations/$id" params={{ id: f.invocation_id }}>
                        记录它的调用
                      </Link>
                    </Button>
                  )}
                </span>
              </CardTitle>
              <Meta
                className="text-sm"
                items={[
                  f.group_id != null ? groupName(f.group_id) : "私聊",
                  <>
                    QQ <span className="font-mono">{f.user_id}</span>
                  </>,
                  <time dateTime={f.created_at}>{fmtTime(f.created_at)}</time>,
                  f.status !== "open" && f.handled_at && (
                    <>
                      {f.handled_by ?? "?"} 处理于 <time dateTime={f.handled_at}>{fmtTime(f.handled_at)}</time>
                    </>
                  ),
                ]}
              />
            </CardHeader>
            <CardContent className="grid gap-3">
              <p className="text-sm whitespace-pre-wrap">{f.summary}</p>
              {f.quote && (
                <blockquote className="border-l-2 pl-3 text-sm whitespace-pre-wrap text-muted-foreground">
                  {f.quote}
                </blockquote>
              )}
              {f.note && (
                <div className="text-sm">
                  <span className="text-muted-foreground">备注：</span>
                  <span className="whitespace-pre-wrap">{f.note}</span>
                </div>
              )}
              <div className="flex gap-2">
                {f.status !== "open" && (
                  <Button
                    variant={f.status === "unverified" ? "default" : "outline"}
                    disabled={handle.isPending}
                    onClick={() => handle.mutate({ path: { feedback_id: f.id }, body: { status: "open", note: f.note } })}
                  >
                    {f.status === "unverified" ? "是反馈，转为未处理" : "重新打开"}
                  </Button>
                )}
                {(CLOSABLE[f.status as Status] ?? []).map((as) => (
                  <Button
                    key={as}
                    variant={as === "done" ? "default" : "outline"}
                    disabled={handle.isPending}
                    onClick={() => {
                      setClosing({ item: f, as });
                      setNote(f.note);
                    }}
                  >
                    {CLOSING[as].action}
                  </Button>
                ))}
              </div>
            </CardContent>
          </Card>
        ))}
      </div>
      {feedback.data && <Pager total={feedback.data.total} limit={LIMIT} offset={offset} onChange={setOffset} />}
      {closing && (
        <FormDialog
          open
          onOpenChange={(o) => !o && setClosing(null)}
          title={`F${closing.item.id} ${CLOSING[closing.as].action}`}
          description={CLOSING[closing.as].hint}
          submitLabel={CLOSING[closing.as].action}
          pending={handle.isPending}
          onSubmit={() =>
            handle.mutate(
              { path: { feedback_id: closing.item.id }, body: { status: closing.as, note } },
              { onSuccess: () => setClosing(null) },
            )
          }
        >
          <Textarea rows={4} aria-label="备注" value={note} onChange={(e) => setNote(e.target.value)} />
        </FormDialog>
      )}
    </div>
  );
}
