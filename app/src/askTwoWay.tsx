import { api, SOURCE_LABEL, type SourceKind } from "./api";
import type { Confirm } from "@/components/common";

type Undecided = { id: number; crate_id: number; crate: string; kind: SourceKind; name: string };

/**
 * Before a sync, ask once whether playlists that were only read so far should be written too.
 * Returns false if the owner cancelled the sync.
 */
export async function askTwoWay(confirm: Confirm, crateId?: number): Promise<boolean> {
  const links = await api<Undecided[]>(`/links/undecided${crateId === undefined ? "" : `?crate_id=${crateId}`}`);
  if (!links.length) return true;
  const answer = await confirm({
    title: "Write to your playlists too?",
    body: (
      <>
        <span className="block">So far Grooveyard only reads from:</span>
        <span className="my-2 block max-h-48 overflow-y-auto">
          {links.map((l) => (
            <span key={l.id} className="block truncate text-foreground">
              {SOURCE_LABEL[l.kind]}: {l.name}
              {crateId === undefined && l.crate !== l.name && <span className="text-muted-foreground"> (crate {l.crate})</span>}
            </span>
          ))}
        </span>
        <span className="block">
          With “Sync both ways”, a crate and its playlists get the same tracks. A track removed in one place is removed in the others,
          including tracks you removed from the crate before.
        </span>
        {links.some((l) => l.kind === "serato") && <span className="mt-2 block text-foreground">Close Serato first, and open it again after the sync.</span>}
      </>
    ),
    action: "Sync both ways",
    other: "Only read",
    safe: true,
  });
  if (!answer) return false;
  await api("/links/decide", { method: "POST", json: { ids: links.map((l) => l.id), two_way: answer === true } });
  return true;
}
