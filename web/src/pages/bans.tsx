import { useMutation, useQuery } from "@tanstack/react-query";
import { GavelIcon } from "lucide-react";
import { type FormEvent, useState } from "react";
import { toast } from "sonner";
import { createBanMutation, deleteBanMutation, listBansOptions } from "@/client/@tanstack/react-query.gen";
import {
  ConfirmButton,
  Empty,
  Field,
  GroupSelect,
  NumberInput,
  OptionSelect,
  PageHeader,
  PendingButton,
  QueryState,
  useGroupName,
} from "@/components/common";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { fmtTime } from "@/lib/format";

const EVERYWHERE = "所有群和私聊";
const UNITS = { minutes: { label: "分钟", minutes: 1 }, hours: { label: "小时", minutes: 60 }, days: { label: "天", minutes: 1440 } };
type Unit = keyof typeof UNITS;

type Form = { userId: number | null; groupId: number | null; amount: number | null; unit: Unit; reason: string };
const EMPTY: Form = { userId: null, groupId: null, amount: 1, unit: "days", reason: "" };

export function BansPage() {
  const bans = useQuery(listBansOptions());
  const groupName = useGroupName();
  const [form, setForm] = useState<Form>(EMPTY);
  const ban = useMutation({
    ...createBanMutation(),
    onSuccess: () => {
      toast.success("已封禁");
      setForm({ ...form, userId: null, reason: "" });
    },
  });
  const lift = useMutation({ ...deleteBanMutation(), onSuccess: () => toast.success("已解除") });
  const minutes = Math.round((form.amount ?? 0) * UNITS[form.unit].minutes);
  const ready = !!form.userId && form.userId > 0 && minutes >= 1;
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!ready || ban.isPending || !form.userId) return;
    ban.mutate({ body: { user_id: form.userId, group_id: form.groupId, minutes, reason: form.reason } });
  };
  return (
    <div className="max-w-5xl">
      <PageHeader
        title="封禁"
        description="被封禁的人在到期之前触发 bot（指令、@、回复）不会得到回应，只会被贴上封禁表情（设置里的 interaction.banned_emoji）；他的消息照常记录。超级管理员不能被封禁。对同一个人、同一范围再封一次，会覆盖原来的时间。"
      />
      <Card className="mb-6">
        <CardContent>
          <form onSubmit={submit} className="flex flex-wrap items-end gap-3">
            <Field label="QQ 号" className="w-40">
              <NumberInput value={form.userId} onChange={(userId) => setForm({ ...form, userId })} />
            </Field>
            <Field label="范围" className="w-64">
              <GroupSelect
                value={form.groupId}
                onChange={(groupId) => setForm({ ...form, groupId })}
                allLabel={EVERYWHERE}
              />
            </Field>
            <Field label="时长" className="w-24">
              <NumberInput value={form.amount} onChange={(amount) => setForm({ ...form, amount })} step="any" />
            </Field>
            <Field label="单位" className="w-24">
              <OptionSelect
                value={form.unit}
                onChange={(unit) => unit && setForm({ ...form, unit: unit as Unit })}
                options={Object.entries(UNITS).map(([value, unit]) => ({ value, label: unit.label }))}
              />
            </Field>
            <Field label="原因" className="w-48">
              <Input value={form.reason} onChange={(e) => setForm({ ...form, reason: e.target.value })} />
            </Field>
            <PendingButton type="submit" pending={ban.isPending} disabled={!ready}>
              {!ban.isPending && <GavelIcon data-icon="inline-start" />}
              封禁
            </PendingButton>
          </form>
        </CardContent>
      </Card>
      <QueryState isLoading={bans.isLoading} error={bans.error} />
      {bans.data?.length === 0 && <Empty description="到期的封禁不会列在这里。">现在没有人被封禁</Empty>}
      {!!bans.data?.length && (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>QQ 号</TableHead>
              <TableHead>范围</TableHead>
              <TableHead>到期</TableHead>
              <TableHead>原因</TableHead>
              <TableHead>操作人</TableHead>
              <TableHead>开始</TableHead>
              <TableHead className="text-right">操作</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {bans.data.map((b) => (
              <TableRow key={b.id}>
                <TableCell className="font-mono">{b.user_id}</TableCell>
                <TableCell>{b.group_id === null ? EVERYWHERE : groupName(b.group_id)}</TableCell>
                <TableCell className="text-xs">{fmtTime(b.until)}</TableCell>
                <TableCell>{b.reason}</TableCell>
                <TableCell className="text-xs">{b.created_by}</TableCell>
                <TableCell className="text-xs">{fmtTime(b.created_at)}</TableCell>
                <TableCell className="text-right">
                  <ConfirmButton
                    variant="outline"
                    title={`解除对 ${b.user_id} 的封禁？`}
                    onConfirm={() => lift.mutate({ path: { ban_id: b.id } })}
                  >
                    解除
                  </ConfirmButton>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </div>
  );
}
