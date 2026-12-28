//! Desktop shell: starts the Python engine as a sidecar and hands its address and token to the UI.

use std::fs::OpenOptions;
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;

use serde::Serialize;
use tauri::{Manager, RunEvent};

#[derive(Clone, Serialize)]
struct EngineInfo {
    url: String,
    token: String,
}

struct Engine {
    info: EngineInfo,
    child: Mutex<Option<Child>>,
}

#[tauri::command]
fn engine_info(state: tauri::State<'_, Engine>) -> EngineInfo {
    state.info.clone()
}

/// Open Spotify's own login page in a window and return the session cookie (sp_dc) once the
/// owner has signed in. The owner types their credentials into Spotify's page; the app never sees
/// them. If a session already exists the window closes almost at once.
#[tauri::command]
async fn spotify_login(app: tauri::AppHandle) -> Result<String, String> {
    use tauri::{WebviewUrl, WebviewWindowBuilder};

    const LABEL: &str = "spotify-login";
    let login: tauri::Url = "https://accounts.spotify.com/login?continue=https%3A%2F%2Fopen.spotify.com%2F"
        .parse()
        .map_err(|e: url::ParseError| e.to_string())?;
    let site: tauri::Url = "https://open.spotify.com/".parse().map_err(|e: url::ParseError| e.to_string())?;
    match app.get_webview_window(LABEL) {
        Some(w) => {
            let _ = w.set_focus();
        }
        None => {
            WebviewWindowBuilder::new(&app, LABEL, WebviewUrl::External(login))
                .title("Log in to Spotify")
                .inner_size(480.0, 760.0)
                .build()
                .map_err(|e| e.to_string())?;
        }
    }
    for _ in 0..900 {
        tokio::time::sleep(std::time::Duration::from_millis(700)).await;
        let Some(w) = app.get_webview_window(LABEL) else {
            return Err("Login window closed".into());
        };
        if let Ok(cookies) = w.cookies_for_url(site.clone()) {
            if let Some(c) = cookies.iter().find(|c| c.name() == "sp_dc" && !c.value().is_empty()) {
                let value = c.value().to_string();
                let _ = w.close();
                return Ok(value);
            }
        }
    }
    Err("Timed out waiting for the Spotify login".into())
}

/// Open Google's own sign-in page and return the YouTube cookies in Netscape format once the owner
/// has signed in. The window is private, so nothing of the session stays behind that could renew
/// the cookies and make the returned ones invalid.
#[tauri::command]
async fn youtube_login(app: tauri::AppHandle) -> Result<String, String> {
    use tauri::{WebviewUrl, WebviewWindowBuilder};

    const LABEL: &str = "youtube-login";
    let login: tauri::Url = "https://accounts.google.com/ServiceLogin?service=youtube&continue=https%3A%2F%2Fwww.youtube.com%2Fsignin%3Faction_handle_signin%3Dtrue%26next%3Dhttps%253A%252F%252Fmusic.youtube.com%252F"
        .parse()
        .map_err(|e: url::ParseError| e.to_string())?;
    let site: tauri::Url = "https://music.youtube.com/".parse().map_err(|e: url::ParseError| e.to_string())?;
    match app.get_webview_window(LABEL) {
        Some(w) => {
            let _ = w.set_focus();
        }
        None => {
            WebviewWindowBuilder::new(&app, LABEL, WebviewUrl::External(login))
                .title("Sign in to YouTube")
                .inner_size(520.0, 760.0)
                .incognito(true)
                .build()
                .map_err(|e| e.to_string())?;
        }
    }
    for _ in 0..900 {
        tokio::time::sleep(std::time::Duration::from_millis(700)).await;
        let Some(w) = app.get_webview_window(LABEL) else {
            return Err("Sign-in window closed".into());
        };
        let on_site = w.url().is_ok_and(|u| u.host_str() == site.host_str());
        let Ok(cookies) = w.cookies_for_url(site.clone()) else { continue };
        let has = |name: &str| cookies.iter().any(|c| c.name() == name && !c.value().is_empty());
        if on_site && has("LOGIN_INFO") && (has("SAPISID") || has("__Secure-3PAPISID")) {
            let text = netscape(&cookies);
            let _ = w.close();
            return Ok(text);
        }
    }
    Err("Timed out waiting for the YouTube sign-in".into())
}

fn netscape(cookies: &[tauri::webview::Cookie<'static>]) -> String {
    cookies
        .iter()
        .filter(|c| !c.value().is_empty())
        .map(|c| {
            let expires = c.expires_datetime().map_or(0, |t| t.unix_timestamp());
            let secure = if c.secure().unwrap_or(false) { "TRUE" } else { "FALSE" };
            format!(".youtube.com\tTRUE\t{}\t{secure}\t{expires}\t{}\t{}", c.path().unwrap_or("/"), c.name(), c.value())
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn engine_dir() -> PathBuf {
    std::env::var("GROOVEYARD_ENGINE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../engine")))
}

fn data_dir() -> PathBuf {
    std::env::var("GROOVEYARD_DATA").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(std::env::var("APPDATA").unwrap_or_else(|_| ".".into())).join("Grooveyard")
    })
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(8765)
}

fn spawn_engine(port: u16, token: &str) -> std::io::Result<Child> {
    let dir = engine_dir();
    let python = dir.join(".venv").join("Scripts").join("python.exe");
    let mut cmd = if python.exists() {
        let mut c = Command::new(python);
        c.args(["-m", "grooveyard.cli", "serve", "--port", &port.to_string()]);
        c
    } else {
        let mut c = Command::new("uv");
        c.args(["run", "--project"]).arg(&dir).args(["grooveyard-engine", "serve", "--port", &port.to_string()]);
        c
    };
    let data = data_dir();
    std::fs::create_dir_all(&data)?;
    let log = OpenOptions::new().create(true).append(true).open(data.join("engine.log"))?;
    cmd.current_dir(&dir)
        .env("GROOVEYARD_TOKEN", token)
        .env("GROOVEYARD_PARENT_PID", std::process::id().to_string())
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(Stdio::null())
        .stdout(Stdio::from(log.try_clone()?))
        .stderr(Stdio::from(log));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd.spawn()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let port = free_port();
    let token = uuid::Uuid::new_v4().simple().to_string();
    let child = spawn_engine(port, &token)
        .map_err(|e| eprintln!("could not start the engine: {e}"))
        .ok();
    let engine = Engine {
        info: EngineInfo { url: format!("http://127.0.0.1:{port}"), token },
        child: Mutex::new(child),
    };

    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .manage(engine)
        .invoke_handler(tauri::generate_handler![engine_info, spotify_login, youtube_login])
        .build(tauri::generate_context!())
        .expect("error while building the app")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                if let Some(mut child) = app.state::<Engine>().child.lock().unwrap().take() {
                    let _ = child.kill();
                }
            }
        });
}
