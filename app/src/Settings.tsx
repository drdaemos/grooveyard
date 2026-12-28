import { useState } from "react";
import { api, spotifyLogin, type Status } from "./api";
import { ErrorText } from "@/components/common";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field, FieldDescription, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";

const SECRETS: { name: string; label: string; hint: string }[] = [
  {
    name: "SPOTIFY_COOKIE",
    label: "Spotify session (sp_dc cookie)",
    hint: "Set by “Log in with Spotify” above. Paste one by hand only if that window does not work for you.",
  },
  { name: "COSINE_CLUB_API_KEY", label: "cosine.club API key", hint: "Sound-based neighbours for electronic music." },
  { name: "LASTFM_API_KEY", label: "Last.fm API key", hint: "What people listen to alongside a track." },
];

export function Settings({ status, onClose, onChanged }: { status: Status; onClose: () => void; onChanged: () => void }) {
  const [values, setValues] = useState<Record<string, string>>({});
  const [folders, setFolders] = useState(status.settings.music_folders.join("\n"));
  const [useRb, setUseRb] = useState(status.settings.use_rekordbox);
  const [login, setLogin] = useState<string | null>(null);
  const [logout, setLogout] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const save = async () => {
    setError(null);
    try {
      for (const [name, value] of Object.entries(values)) {
        if (value.trim() || (name === "SPOTIFY_COOKIE" && logout)) await api(`/secrets/${name}`, { method: "PUT", json: { value } });
      }
      await api("/settings", {
        method: "PUT",
        json: { music_folders: folders.split("\n").map((f) => f.trim()).filter(Boolean), use_rekordbox: useRb },
      });
      onChanged();
      onClose();
    } catch (e) {
      setError(String(e));
    }
  };

  const check = async () => {
    setLogin("checking…");
    const r = await api<{ ok: boolean; name?: string; error?: string }>("/spotify/me");
    setLogin(r.ok ? `Logged in${r.name ? ` as ${r.name}` : ""}` : `Not logged in: ${r.error}`);
  };

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[90vh] overflow-auto sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>Settings</DialogTitle>
        </DialogHeader>
        <FieldGroup>
          <div className="flex flex-wrap items-center gap-2">
            <Button
              onClick={async () => {
                setLogin("Waiting for you to log in…");
                try {
                  await spotifyLogin();
                  onChanged();
                  await check();
                } catch (e) {
                  setLogin(String(e));
                }
              }}
            >
              {status.secrets.SPOTIFY_COOKIE ? "Log in to Spotify again" : "Log in with Spotify"}
            </Button>
            {status.secrets.SPOTIFY_COOKIE && (
              <>
                <Button variant="ghost" onClick={check}>
                  Check login
                </Button>
                <Button
                  variant="ghost"
                  onClick={() => {
                    setLogout(true);
                    setValues({ ...values, SPOTIFY_COOKIE: "" });
                    setLogin("You will be logged out when you save.");
                  }}
                >
                  Log out
                </Button>
              </>
            )}
            <span className="text-xs text-muted-foreground">{login ?? "Lists your playlists and adds kept tracks to them."}</span>
          </div>
          {SECRETS.map((s) => (
            <Field key={s.name}>
              <FieldLabel htmlFor={s.name}>
                {s.label}
                {status.secrets[s.name] ? (
                  <Badge variant="outline" className="border-success/40 text-success">
                    set
                  </Badge>
                ) : (
                  <Badge variant="outline">not set</Badge>
                )}
              </FieldLabel>
              <Input
                id={s.name}
                type="password"
                placeholder={status.secrets[s.name] ? "leave empty to keep" : ""}
                value={values[s.name] ?? ""}
                onChange={(e) => setValues({ ...values, [s.name]: e.target.value })}
              />
              <FieldDescription>{s.hint}</FieldDescription>
            </Field>
          ))}
          <Field>
            <FieldLabel htmlFor="folders">Music folders (one per line)</FieldLabel>
            <Textarea id="folders" rows={4} value={folders} onChange={(e) => setFolders(e.target.value)} />
          </Field>
          <Field orientation="horizontal">
            <Checkbox id="use-rb" checked={useRb} onCheckedChange={(v) => setUseRb(!!v)} />
            <FieldLabel htmlFor="use-rb">Read the rekordbox collection on import</FieldLabel>
          </Field>
          <p className="text-xs text-muted-foreground">Secrets are stored in Windows Credential Manager. Data lives in %APPDATA%\Grooveyard.</p>
          <ErrorText>{error}</ErrorText>
        </FieldGroup>
        <DialogFooter>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button onClick={save}>Save</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
