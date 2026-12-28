import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ExternalLinkIcon, ImageOffIcon, ImagesIcon, XIcon } from "lucide-react";
import { useState } from "react";
import type { ImageOut } from "@/client";
import { imageStatsOptions, searchImagesOptions } from "@/client/@tanstack/react-query.gen";
import {
  DetailDialog,
  Empty,
  FilterBar,
  GroupSelect,
  Meta,
  OptionSelect,
  PageHeader,
  Pager,
  QueryState,
  useDebounced,
  useGroupName,
} from "@/components/common";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { fmtTime } from "@/lib/format";

const LIMIT = 60;

export function ImagesPage() {
  const [q, setQ] = useState("");
  const debouncedQ = useDebounced(q, 500).trim();
  const [like, setLike] = useState<number | null>(null);
  const [groupId, setGroupId] = useState<number | null>(null);
  const [kind, setKind] = useState<string | null>(null);
  const [days, setDays] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState<ImageOut | null>(null);
  const stats = useQuery(imageStatsOptions());
  const images = useQuery({
    ...searchImagesOptions({
      query: {
        q: like === null ? debouncedQ || null : null,
        like,
        group_id: groupId,
        kind: kind as "photo" | "sticker" | null,
        days: days === null ? null : Number(days),
        limit: LIMIT,
        offset,
      },
    }),
    placeholderData: keepPreviousData,
  });
  // Every filter change starts from the first page.
  const filter =
    <T,>(set: (v: T) => void) =>
    (v: T) => {
      set(v);
      setOffset(0);
    };
  const findLike = (id: number) => {
    filter(setLike)(id);
    setSelected(null);
  };
  return (
    <div>
      <PageHeader
        title="图片"
        description="群友发过的照片和表情包，按画面内容搜索，不输入时按时间从新到旧列出。QQ 大约 30 天后删图，之后只能看缓存里的；缓存满了先清掉最久没出现的，清掉的图仍能搜到谁在什么时候发过。"
      />
      {stats.data && (
        <Meta
          className="mb-4"
          items={[
            `共 ${stats.data.total} 张`,
            `能搜到 ${stats.data.indexed} 张`,
            `缓存 ${stats.data.cached} 张，${(stats.data.cached_bytes / 1024 / 1024).toFixed(0)} MB`,
            stats.data.pending > 0 && `待下载 ${stats.data.pending} 张`,
            stats.data.failed > 0 && `下载失败 ${stats.data.failed} 张`,
          ]}
        />
      )}
      <FilterBar>
        {like === null ? (
          <Input
            className="w-72"
            placeholder="描述画面或图里的字，如：显卡价格截图"
            aria-label="按画面搜索图片"
            value={q}
            onChange={(e) => filter(setQ)(e.target.value)}
          />
        ) : (
          <Button variant="secondary" onClick={() => filter(setLike)(null)}>
            和图片 #{like} 相似的 <XIcon data-icon="inline-end" aria-label="取消" />
          </Button>
        )}
        <GroupSelect className="w-56" value={groupId} onChange={filter(setGroupId)} />
        <OptionSelect
          className="w-28"
          aria-label="类型"
          value={kind}
          onChange={filter(setKind)}
          noneLabel="全部类型"
          options={[
            { value: "photo", label: "照片" },
            { value: "sticker", label: "表情包" },
          ]}
        />
        <OptionSelect
          className="w-32"
          aria-label="时间"
          value={days}
          onChange={filter(setDays)}
          noneLabel="全部时间"
          options={[
            { value: "1", label: "最近 1 天" },
            { value: "7", label: "最近 7 天" },
            { value: "30", label: "最近 30 天" },
          ]}
        />
      </FilterBar>
      <QueryState isLoading={images.isLoading} error={images.error} />
      {images.data?.items.length === 0 && <Empty>没有符合条件的图片</Empty>}
      {!!images.data?.items.length && !images.error && (
        <div className="grid grid-cols-[repeat(auto-fill,minmax(13rem,1fr))] gap-4">
          {images.data.items.map((image) => (
            <ImageCard key={image.id} image={image} onOpen={() => setSelected(image)} />
          ))}
        </div>
      )}
      {images.data && <Pager total={images.data.total} limit={LIMIT} offset={offset} onChange={setOffset} />}
      {selected && <ImageDialog image={selected} onClose={() => setSelected(null)} onFindLike={findLike} />}
    </div>
  );
}

/** The picture, or a note when neither the cache nor QQ has it any more. */
function Picture({ image, className }: { image: ImageOut; className: string }) {
  const [gone, setGone] = useState(false);
  if (gone)
    return (
      <span className="flex flex-col items-center gap-1 text-xs text-muted-foreground">
        <ImageOffIcon className="size-5" aria-hidden />
        {image.status === "pending" ? "还没下载到" : "图片已经没有了"}
      </span>
    );
  return (
    <img
      src={`/api/images/${image.id}/image`}
      alt={`图片 #${image.id}`}
      loading="lazy"
      className={className}
      onError={() => setGone(true)}
    />
  );
}

function ImageCard({ image, onOpen }: { image: ImageOut; onOpen: () => void }) {
  const last = image.sent[0];
  return (
    <button
      type="button"
      onClick={onOpen}
      className="flex cursor-pointer flex-col gap-2 rounded-lg border p-3 text-left text-sm transition-colors hover:border-foreground/30"
    >
      <div className="flex h-40 w-full items-center justify-center rounded-md bg-muted/40">
        <Picture image={image} className="max-h-40 max-w-full object-contain" />
      </div>
      <div className="flex flex-wrap items-center gap-1">
        {image.similarity !== null && <Badge variant="secondary">相似度 {image.similarity.toFixed(2)}</Badge>}
        {!!image.frames && image.frames > 1 && <Badge variant="outline">动图</Badge>}
        {image.times > 1 && <Badge variant="outline">发过 {image.times} 次</Badge>}
      </div>
      {last && <Meta items={[last.sender_name || last.user_id, fmtTime(last.sent_at)]} />}
    </button>
  );
}

function ImageDialog({
  image,
  onClose,
  onFindLike,
}: {
  image: ImageOut;
  onClose: () => void;
  onFindLike: (id: number) => void;
}) {
  const groupName = useGroupName();
  return (
    <DetailDialog
      open
      onOpenChange={(o) => !o && onClose()}
      className="sm:max-w-4xl"
      title={`图片 #${image.id}`}
      description={`发过 ${image.times} 次，最早 ${fmtTime(image.first_sent)}`}
    >
      <div className="grid gap-4 text-sm md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="flex flex-col gap-2">
          <div className="flex min-h-48 items-center justify-center rounded-md bg-muted/40 p-2">
            <Picture image={image} className="max-h-[60svh] max-w-full object-contain" />
          </div>
          <div className="flex items-center gap-2">
            <Button size="sm" variant="outline" onClick={() => onFindLike(image.id)}>
              <ImagesIcon data-icon="inline-start" /> 找相似的
            </Button>
            <Button size="sm" variant="outline" asChild>
              <a href={`/api/images/${image.id}/image`} target="_blank" rel="noreferrer noopener">
                打开图片 <ExternalLinkIcon data-icon="inline-end" />
              </a>
            </Button>
          </div>
          {!!image.width && !!image.height && (
            <Meta items={[`原图宽 ${image.width}`, `高 ${image.height}`, !!image.frames && image.frames > 1 && `${image.frames} 帧`]} />
          )}
        </div>
        <ul className="flex flex-col gap-3">
          {image.sent.map((s) => (
            <li key={s.message_id} className="flex flex-col gap-0.5">
              <span className="font-medium">
                {s.sender_name || "—"} <span className="font-mono text-xs text-muted-foreground">{s.user_id}</span>
              </span>
              <Meta items={[groupName(s.group_id), fmtTime(s.sent_at), `消息 #${s.message_id}`]} />
              <p className="line-clamp-3 break-words text-muted-foreground">{s.text}</p>
            </li>
          ))}
          {image.times > image.sent.length && (
            <li className="text-xs text-muted-foreground">只列出最近 {image.sent.length} 次</li>
          )}
        </ul>
      </div>
    </DetailDialog>
  );
}
