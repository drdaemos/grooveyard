import { useState } from "react";
import { api, spotifyLogin, youtubeLogin, type Status } from "./api";
import { ErrorText } from "@/components/common";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field, FieldDescription, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";

const SECRETS: { name: string; label: string; hint: string; plain?: boolean }[] = [
  {
    name: "SPOTIFY_COOKIE",
    label: "Spotify session (sp_dc cookie)",
    hint: "Set by “Log in with Spotify” above. Paste one by hand only if that window does not work for you.",
  },
  { name: "COSINE_CLUB_API_KEY", label: "cosine.club API key", hint: "Sound-based neighbours for electronic music." },
  { name: "LASTFM_API_KEY", label: "Last.fm API key", hint: "What people listen to alongside a track." },
  {
    name: "SOULSEEK_USERNAME",
    label: "Soulseek username",
    hint: "Separate from SoulseekQt. Use a new name here: one account works in one program at a time. A new name and password create the account.",
    plain: true,
  },
  { name: "SOULSEEK_PASSWORD", label: "Soulseek password", hint: "Soulseek sends passwords unencrypted, so use one you use nowhere else." },
];

export function Settings({ status, onClose, onChanged }: { status: Status; onClose: () => void; onChanged: () => void }) {
  const [values, setValues] = useState<Record<string, string>>({});
  const [folders, setFolders] = useState(status.settings.music_folders.join("\n"));
  const [useRb, setUseRb] = useState(status.settings.use_rekordbox);
  const [login, setLogin] = useState<string | null>(null);
  const [logout, setLogout] = useState(false);
  const [folder, setFolder] = useState(status.settings.download_folder);
  const [openPort, setOpenPort] = useState(status.settings.soulseek_open_port);
  const [youtube, setYoutube] = useState<string | null>(null);
  const [soulseek, setSoulseek] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const store = async () => {
    for (const [name, value] of Object.entries(values)) {
      if (value.trim() || (name === "SPOTIFY_COOKIE" && logout)) await api(`/secrets/${name}`, { method: "PUT", json: { value } });
    }
    await api("/settings", {
      method: "PUT",
      json: {
        music_folders: folders.split("\n").map((f) => f.trim()).filter(Boolean),
        use_rekordbox: useRb,
        download_folder: folder.trim(),
        soulseek_open_port: openPort,
      },
    });
    onChanged();
  };

  const save = async () => {
    setError(null);
    try {
      await store();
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

  const checkSoulseek = async () => {
    setSoulseek("saving and signing in…");
    try {
      await store();
      const r = await api<{ ok: boolean; name?: string; error?: string }>("/soulseek/me");
      setSoulseek(r.ok ? `Signed in as ${r.name}` : r.error ?? "failed");
    } catch (e) {
      setSoulseek(String(e));
    }
  };

  const checkYoutube = async () => {
    setYoutube("asking YouTube for a 256 kbps song…");
    try {
      const r = await api<{ ok: boolean; error?: string }>("/youtube/me");
      setYoutube(r.ok ? "Signed in. 256 kbps is available." : r.error ?? "failed");
    } catch (e) {
      setYoutube(String(e));
    }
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
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="outline"
              onClick={async () => {
                setYoutube("Waiting for you to sign in…");
                try {
                  await youtubeLogin();
                  onChanged();
                  await checkYoutube();
                } catch (e) {
                  setYoutube(String(e));
                }
              }}
            >
              {status.secrets.YOUTUBE_COOKIES ? "Sign in to YouTube again" : "Sign in with YouTube Premium"}
            </Button>
            {status.secrets.YOUTUBE_COOKIES && (
              <>
                <Button variant="ghost" onClick={checkYoutube}>
                  Check 256 kbps
                </Button>
                <Button
                  variant="ghost"
                  onClick={async () => {
                    try {
                      await api("/secrets/YOUTUBE_COOKIES", { method: "PUT", json: { value: "" } });
                      setYoutube("Signed out.");
                      onChanged();
                    } catch (e) {
                      setYoutube(String(e));
                    }
                  }}
                >
                  Sign out
                </Button>
              </>
            )}
            <span className="selectable text-xs text-muted-foreground">
              {youtube ?? "Downloads at 256 kbps. YouTube does not allow downloaders and may suspend an account that uses one."}
            </span>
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
                type={s.plain ? "text" : "password"}
                autoComplete="off"
                placeholder={status.secrets[s.name] ? "leave empty to keep" : ""}
                value={values[s.name] ?? ""}
                onChange={(e) => setValues({ ...values, [s.name]: e.target.value })}
              />
              <FieldDescription>{s.hint}</FieldDescription>
            </Field>
          ))}
          <div className="flex flex-wrap items-center gap-2">
            <Button variant="outline" onClick={checkSoulseek}>
              Save and test Soulseek login
            </Button>
            <span className="selectable text-xs text-muted-foreground">{soulseek ?? "Grooveyard shares none of your files. Some users only send files to people who share."}</span>
          </div>
          <Field orientation="horizontal">
            <Checkbox id="open-port" checked={openPort} onCheckedChange={(v) => setOpenPort(!!v)} />
            <FieldLabel htmlFor="open-port">Open a router port for Soulseek (UPnP), so more users can connect</FieldLabel>
          </Field>
          <Field>
            <FieldLabel htmlFor="download-folder">Download folder</FieldLabel>
            <Input id="download-folder" placeholder={status.download_folder} value={folder} onChange={(e) => setFolder(e.target.value)} />
            <FieldDescription>Files are named “Artist - Title”.</FieldDescription>
          </Field>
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
