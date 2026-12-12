//! `zword-mcp setup`: add zword-mcp to the MCP configuration of Claude Code,
//! Claude Desktop, Cursor, Pi and Antigravity in one step.
//!
//! The entry names this executable, a store and an import root by absolute
//! path; setup creates both directories. An entry that already exists under
//! the same name is never replaced without `--force`, a file that is not
//! valid JSON is never rewritten, and a file that is changed is first copied
//! beside itself. `--print` shows every action and writes nothing. Nothing
//! here uses the network.

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use clap::{Args, ValueEnum};
use serde_json::{Map, Value, json};

#[derive(Args, Debug, Clone)]
pub struct SetupArgs {
    /// Client to configure; repeat for several. Defaults to every client
    /// whose configuration directory exists.
    #[arg(long, value_enum)]
    pub client: Vec<Client>,
    /// Show what would be written and create nothing.
    #[arg(long)]
    pub print: bool,
    /// Replace an existing entry of the same name.
    #[arg(long)]
    pub force: bool,
    /// Name of the server entry.
    #[arg(long, default_value = "zword")]
    pub name: String,
    /// Store directory, created if absent. Defaults to ~/zword/store.
    #[arg(long)]
    pub store: Option<PathBuf>,
    /// Directory clients may import files from, created if absent.
    /// Defaults to ~/zword/samples.
    #[arg(long)]
    pub import_root: Option<PathBuf>,
    /// Tools the server offers, as its --tools option takes them: compact
    /// (the default: common tools plus bounded discovery and invocation),
    /// core, all, apple, bytecode, console, or tool names, separated by commas
    /// (core,apple adds the Apple tools). Setup checks the list, writes it
    /// into the entry and reports how many tools and bytes of descriptions
    /// it selects.
    #[arg(long)]
    pub tools: Option<String>,
    /// Project directory whose .mcp.json Claude Code reads. Defaults to the
    /// current directory.
    #[arg(long)]
    pub project_dir: Option<PathBuf>,
    /// Windows: a SID the access-control check of the store and output
    /// folders treats as trusted (see docs/install.md). Setup checks the
    /// store with it and writes it into the entry. Repeatable.
    #[arg(long = "trust-windows-sid", value_name = "SID")]
    pub trust_windows_sid: Vec<String>,
    /// Windows: refuse a store whose parents other accounts can change
    /// (see docs/install.md). Setup checks the store with it and writes it
    /// into the entry.
    #[arg(long = "strict-path-trust")]
    pub strict_path_trust: bool,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Client {
    ClaudeCode,
    ClaudeDesktop,
    Cursor,
    Pi,
    Antigravity,
}

impl Client {
    const ALL: [Client; 5] = [
        Client::ClaudeCode,
        Client::ClaudeDesktop,
        Client::Cursor,
        Client::Pi,
        Client::Antigravity,
    ];

    fn label(self) -> &'static str {
        match self {
            Client::ClaudeCode => "Claude Code",
            Client::ClaudeDesktop => "Claude Desktop",
            Client::Cursor => "Cursor",
            Client::Pi => "Pi",
            Client::Antigravity => "Antigravity",
        }
    }
}

/// Where the clients keep their files on this machine.
#[derive(Debug, Clone)]
pub struct Environment {
    pub home: PathBuf,
    /// `%APPDATA%` on Windows.
    pub appdata: Option<PathBuf>,
    /// `$XDG_CONFIG_HOME` elsewhere.
    pub xdg_config: Option<PathBuf>,
    /// `$PI_CODING_AGENT_DIR`; `~/.pi/agent` when unset.
    pub pi_agent_dir: Option<PathBuf>,
    /// `std::env::consts::OS`.
    pub os: &'static str,
    pub current_dir: PathBuf,
    /// The zword-mcp executable the entry launches.
    pub executable: PathBuf,
    /// Whether the server will accept the store location: the error it
    /// would give, or the notes it would print.
    pub store_check: fn(&Path) -> Result<Vec<String>>,
}

impl Environment {
    /// This process's environment.
    pub fn current() -> Result<Self> {
        let home = std::env::var_os("HOME")
            .filter(|home| !home.is_empty())
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from)
            .context("neither HOME nor USERPROFILE is set; pass --store and --import-root")?;
        Ok(Self {
            home,
            appdata: std::env::var_os("APPDATA").map(PathBuf::from),
            xdg_config: std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from),
            pi_agent_dir: std::env::var_os("PI_CODING_AGENT_DIR")
                .filter(|directory| !directory.is_empty())
                .map(PathBuf::from),
            os: std::env::consts::OS,
            current_dir: std::env::current_dir()?,
            executable: std::env::current_exe().context("finding the zword-mcp executable")?,
            store_check: |_| Ok(Vec::new()),
        })
    }

    /// The directory whose presence says the client is installed, and the
    /// configuration file in it.
    fn config(&self, client: Client, project: &Path) -> (PathBuf, PathBuf) {
        match client {
            // Project scope: the file Claude Code reads for this directory
            // and that may be checked in. The user-scope file
            // (~/.claude.json) is Claude Code's own state, which it rewrites
            // while it runs, so setup prints the command for that instead.
            Client::ClaudeCode => (self.home.join(".claude"), project.join(".mcp.json")),
            Client::ClaudeDesktop => {
                let directory = match self.os {
                    "windows" => self
                        .appdata
                        .clone()
                        .unwrap_or_else(|| self.home.join("AppData").join("Roaming"))
                        .join("Claude"),
                    "macos" => self
                        .home
                        .join("Library")
                        .join("Application Support")
                        .join("Claude"),
                    _ => self
                        .xdg_config
                        .clone()
                        .unwrap_or_else(|| self.home.join(".config"))
                        .join("Claude"),
                };
                let file = directory.join("claude_desktop_config.json");
                (directory, file)
            }
            Client::Cursor => {
                let directory = self.home.join(".cursor");
                let file = directory.join("mcp.json");
                (directory, file)
            }
            // User-level, like `pi mcp add`: a project's .pi/mcp.json needs
            // project trust. Pi expands a leading `~` in
            // PI_CODING_AGENT_DIR; a relative value is taken from here.
            Client::Pi => {
                let directory = match &self.pi_agent_dir {
                    Some(directory) => {
                        absolute(&home_expanded(directory, &self.home), &self.current_dir)
                    }
                    None => self.home.join(".pi").join("agent"),
                };
                let file = directory.join("mcp.json");
                (directory, file)
            }
            // Global configuration shared by Antigravity App, IDE and CLI.
            Client::Antigravity => {
                let directory = self.home.join(".gemini").join("config");
                let file = directory.join("mcp_config.json");
                (directory, file)
            }
        }
    }

    fn detected(&self, client: Client) -> bool {
        match client {
            Client::ClaudeCode => {
                self.home.join(".claude").is_dir() || self.home.join(".claude.json").is_file()
            }
            // Any of ~/.pi, the agent directory, or the env override.
            Client::Pi => {
                self.config(client, &self.current_dir).0.is_dir()
                    || self.pi_agent_dir.is_some()
                    || self.home.join(".pi").is_dir()
            }
            // Check Antigravity-specific subdirectories rather than bare ~/.gemini
            // so unrelated Gemini tools do not trigger Antigravity detection.
            Client::Antigravity => {
                let gemini = self.home.join(".gemini");
                gemini.join("config").is_dir()
                    || gemini.join("antigravity").is_dir()
                    || gemini.join("antigravity-cli").is_dir()
            }
            _ => self.config(client, &self.current_dir).0.is_dir(),
        }
    }
}

/// The tools a `--tools` list selects: what a client loads at start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolList {
    pub names: Vec<String>,
    /// Bytes of the tools' names, descriptions and argument schemas, as
    /// `tools/list` sends them.
    pub bytes: usize,
}

impl ToolList {
    fn summary(&self) -> String {
        format!(
            "{} tools, {} KB of tool descriptions in the client",
            self.names.len(),
            self.bytes.div_ceil(1024)
        )
    }
}

/// What setup did, or would do, for one client.
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Written,
    Unchanged,
    /// An entry of that name exists and differs; `--force` was not given.
    Kept,
    Failed(String),
}

fn absolute(path: &Path, base: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    };
    std::path::absolute(&joined).unwrap_or(joined)
}

/// `path` with a leading `~` component replaced by `home`, as Pi reads
/// PI_CODING_AGENT_DIR. `~user` is left as it is.
fn home_expanded(path: &Path, home: &Path) -> PathBuf {
    match path.strip_prefix("~") {
        Ok(rest) if rest.as_os_str().is_empty() => home.to_path_buf(),
        Ok(rest) => home.join(rest),
        Err(_) => path.to_path_buf(),
    }
}

/// The server entry for one client.
fn entry(client: Client, command: &Path, arguments: &[String]) -> Value {
    let mut entry = json!({
        "command": command.to_string_lossy(),
        "args": arguments,
    });
    if client == Client::ClaudeCode {
        entry["type"] = json!("stdio");
    }
    entry
}

/// Add `entry` under `mcpServers.<name>` of the JSON file at `file`.
fn configure(
    file: &Path,
    name: &str,
    entry: &Value,
    force: bool,
    print: bool,
) -> Result<(Outcome, String)> {
    let mut document = match fs::read(file) {
        Ok(bytes) if bytes.iter().all(u8::is_ascii_whitespace) => Value::Object(Map::new()),
        Ok(bytes) => match serde_json::from_slice::<Value>(&bytes) {
            Ok(document @ Value::Object(_)) => document,
            Ok(_) => bail!(
                "{} does not hold a JSON object; it was not changed",
                file.display()
            ),
            Err(error) => bail!(
                "{} is not valid JSON ({error}); it was not changed",
                file.display()
            ),
        },
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Value::Object(Map::new()),
        Err(error) => return Err(error).with_context(|| format!("reading {}", file.display())),
    };
    let existed = file.exists();
    let servers = document
        .as_object_mut()
        .expect("document is an object")
        .entry("mcpServers")
        .or_insert_with(|| Value::Object(Map::new()));
    let Value::Object(servers) = servers else {
        bail!(
            "mcpServers in {} is not a JSON object; it was not changed",
            file.display()
        );
    };
    match servers.get(name) {
        Some(existing) if existing == entry => {
            return Ok((
                Outcome::Unchanged,
                format!("{}: entry {name} is already configured", file.display()),
            ));
        }
        Some(existing) if !force => {
            return Ok((
                Outcome::Kept,
                format!(
                    "{}: an entry named {name} exists and differs, so it was kept \
                     (pass --force to replace it, or --name for another entry): {existing}",
                    file.display()
                ),
            ));
        }
        _ => {}
    }
    let replaced = servers.insert(name.to_owned(), entry.clone()).is_some();
    let verb = if replaced { "replace" } else { "add" };
    if print {
        return Ok((
            Outcome::Written,
            format!("{}: would {verb} entry {name}", file.display()),
        ));
    }
    if let Some(directory) = file.parent() {
        fs::create_dir_all(directory)
            .with_context(|| format!("creating {}", directory.display()))?;
    }
    let mut note = String::new();
    if existed {
        let backup = file.with_file_name(format!(
            "{}.zword-backup",
            file.file_name().unwrap_or_default().to_string_lossy()
        ));
        fs::copy(file, &backup).with_context(|| format!("backing up {}", file.display()))?;
        note = format!("; the previous file is at {}", backup.display());
    }
    let mut text = serde_json::to_string_pretty(&document)?;
    text.push('\n');
    let temporary = file.with_file_name(format!(
        ".{}.zword-setup",
        file.file_name().unwrap_or_default().to_string_lossy()
    ));
    fs::write(&temporary, text).with_context(|| format!("writing {}", temporary.display()))?;
    fs::rename(&temporary, file).with_context(|| format!("replacing {}", file.display()))?;
    Ok((
        Outcome::Written,
        format!(
            "{}: {}ed entry {name}{note}",
            file.display(),
            verb.trim_end_matches('e')
        ),
    ))
}

/// The `--tools` list setup writes when none is given.
pub const DEFAULT_TOOLS: &str = "compact";

/// Run setup. Returns the outcome per client; `out` receives the report.
/// `tools` resolves a `--tools` list as the server does; a list the server
/// would refuse is refused here, before anything is written.
pub fn run(
    args: &SetupArgs,
    environment: &Environment,
    tools: &dyn Fn(&str) -> Result<ToolList>,
    out: &mut dyn Write,
) -> Result<Vec<(Client, Outcome)>> {
    // Compact starts with common tools and reaches specialists through
    // discovery and invocation without loading their schemas at startup.
    let selection = args.tools.as_deref().unwrap_or(DEFAULT_TOOLS);
    let selected = tools(selection)
        .with_context(|| format!("--tools {selection} is not a list the server accepts"))?;
    let zword_home = environment.home.join("zword");
    let store = absolute(
        args.store.as_deref().unwrap_or(&zword_home.join("store")),
        &environment.current_dir,
    );
    let import_root = absolute(
        args.import_root
            .as_deref()
            .unwrap_or(&zword_home.join("samples")),
        &environment.current_dir,
    );
    let project = absolute(
        args.project_dir
            .as_deref()
            .unwrap_or(&environment.current_dir),
        &environment.current_dir,
    );
    let command = absolute(&environment.executable, &environment.current_dir);
    let mut arguments = vec![
        "--store".to_owned(),
        store.to_string_lossy().into_owned(),
        "--import-root".to_owned(),
        import_root.to_string_lossy().into_owned(),
    ];
    arguments.extend(["--tools".to_owned(), selection.to_owned()]);
    for sid in &args.trust_windows_sid {
        arguments.extend(["--trust-windows-sid".to_owned(), sid.clone()]);
    }
    if args.strict_path_trust {
        arguments.push("--strict-path-trust".to_owned());
    }
    let created = if args.print {
        "would be created"
    } else {
        "created"
    };
    writeln!(
        out,
        "zword-mcp setup{}",
        if args.print {
            " (dry run: nothing is written)"
        } else {
            ""
        }
    )?;
    writeln!(out, "  server:      {}", command.display())?;
    for (label, directory) in [("store", &store), ("import root", &import_root)] {
        if directory.is_dir() {
            writeln!(out, "  {label:<12} {} (exists)", directory.display())?;
        } else {
            if !args.print {
                fs::create_dir_all(directory)
                    .with_context(|| format!("creating {}", directory.display()))?;
            }
            writeln!(out, "  {label:<12} {} ({created})", directory.display())?;
        }
    }
    // A store the server would refuse is said here, with the folder, the
    // principal and the commands, before any client is configured.
    match (environment.store_check)(&store) {
        Ok(notes) => {
            for note in notes {
                writeln!(out, "  note: {note}")?;
            }
        }
        Err(error) if args.print => {
            writeln!(
                out,
                "  The server would refuse this store location:\n{error:#}"
            )?;
        }
        Err(error) => {
            return Err(error.context(format!(
                "zword-mcp would refuse the store location {}; no client was configured",
                store.display()
            )));
        }
    }
    writeln!(out, "  {:<12} {selection}: {}", "tools", selected.summary())?;
    if args.tools.is_none()
        && let Ok(all) = tools("all")
    {
        // The short list is the default; say how to reach the others.
        writeln!(
            out,
            "               compact is the default: {}. Discover specialists with \
             discover_tools and call them with invoke_tool. For every direct tool rerun \
             with --tools all ({}), or select groups with --tools core,apple, \
             --tools core,bytecode, or --tools core,console.",
            selected.names.join(", "),
            all.summary()
        )?;
    }
    let clients: Vec<Client> = if args.client.is_empty() {
        Client::ALL
            .into_iter()
            .filter(|client| environment.detected(*client))
            .collect()
    } else {
        let mut chosen: Vec<Client> = Vec::new();
        for client in &args.client {
            if !chosen.contains(client) {
                chosen.push(*client);
            }
        }
        chosen
    };
    if clients.is_empty() {
        writeln!(
            out,
            "No Claude Code, Claude Desktop, Cursor, Pi or Antigravity configuration directory \
             was found, so no file was changed. Add this entry under \"mcpServers\" in your \
             client's MCP configuration, or rerun with --client:"
        )?;
        writeln!(
            out,
            "{}",
            serde_json::to_string_pretty(
                &json!({ &args.name: entry(Client::ClaudeDesktop, &command, &arguments) })
            )?
        )?;
    }
    let mut outcomes = Vec::new();
    for client in clients {
        let (_, file) = environment.config(client, &project);
        let value = entry(client, &command, &arguments);
        let outcome = match configure(&file, &args.name, &value, args.force, args.print) {
            Ok((outcome, message)) => {
                writeln!(out, "{}: {message}", client.label())?;
                outcome
            }
            Err(error) => {
                writeln!(out, "{}: failed: {error:#}", client.label())?;
                Outcome::Failed(format!("{error:#}"))
            }
        };
        if client == Client::ClaudeCode {
            let mut line = format!("claude mcp add --scope user {} --", args.name);
            for word in
                std::iter::once(command.to_string_lossy().into_owned()).chain(arguments.clone())
            {
                line.push(' ');
                if word.contains([' ', '"', '\'', '\\']) {
                    line.push_str(&format!("\"{}\"", word.replace('"', "\\\"")));
                } else {
                    line.push_str(&word);
                }
            }
            writeln!(
                out,
                "  Claude Code reads {} in that project. For every project, run: {line}",
                file.display()
            )?;
        }
        if client == Client::Pi {
            writeln!(
                out,
                "  Pi reads {} in every project and loads it at start-up (or after /reload). \
                 For one project only, add the same entry to .pi/mcp.json there; Pi reads a \
                 project's MCP servers after it is granted project trust. `pi mcp list` shows \
                 whether the server connected.",
                file.display()
            )?;
        }
        if client == Client::Antigravity {
            writeln!(
                out,
                "  Antigravity reads {} globally across workspaces (Antigravity App, IDE and CLI). \
                 For one workspace only, add the same entry to .agents/mcp_config.json there. \
                 `agy mcp list` or `/mcp` shows whether the server connected.",
                file.display()
            )?;
        }
        outcomes.push((client, outcome));
    }
    if outcomes
        .iter()
        .any(|(_, outcome)| *outcome == Outcome::Written)
        && !args.print
    {
        writeln!(
            out,
            "Restart the client to load the server. Put the binaries to analyze under {}, \
             then ask for example: decompile main in <file>.",
            import_root.display()
        )?;
    }
    Ok(outcomes)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "zword-setup-{name}-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn environment(root: &Path, os: &'static str) -> Environment {
        Environment {
            home: root.join("home"),
            appdata: Some(root.join("appdata")),
            xdg_config: None,
            pi_agent_dir: None,
            os,
            current_dir: root.join("project"),
            executable: root.join("bin").join("zword-mcp"),
            store_check: |_| Ok(Vec::new()),
        }
    }

    fn args(clients: &[Client]) -> SetupArgs {
        SetupArgs {
            client: clients.to_vec(),
            print: false,
            force: false,
            name: "zword".to_owned(),
            store: None,
            import_root: None,
            tools: None,
            project_dir: None,
            trust_windows_sid: Vec::new(),
            strict_path_trust: false,
        }
    }

    fn read(path: &Path) -> Value {
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    }

    /// A stand-in for the server's catalog.
    fn catalog(selection: &str) -> Result<ToolList> {
        let names = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect();
        match selection {
            "all" => Ok(ToolList {
                names: names(&["find_function", "decompile", "dyld_cache", "read_function"]),
                bytes: 4 * 1024,
            }),
            "core" => Ok(ToolList {
                names: names(&["find_function", "decompile"]),
                bytes: 1500,
            }),
            "compact" => Ok(ToolList {
                names: names(&[
                    "find_function",
                    "decompile",
                    "discover_tools",
                    "invoke_tool",
                ]),
                bytes: 1800,
            }),
            other => bail!("unknown tool or tool set {other}"),
        }
    }

    fn run_quiet(args: &SetupArgs, environment: &Environment) -> (Vec<(Client, Outcome)>, String) {
        let mut out = Vec::new();
        let outcomes = run(args, environment, &catalog, &mut out).unwrap();
        (outcomes, String::from_utf8(out).unwrap())
    }

    /// Setup configures compact by default, reports its size, and retains
    /// explicit core and all selections. A list the server would refuse
    /// changes nothing.
    #[test]
    fn the_tool_list_is_reported_offered_and_checked() {
        let scratch = Scratch::new("tools");
        let environment = environment(&scratch.0, "linux");
        let (_, report) = run_quiet(&args(&[Client::Cursor]), &environment);
        assert!(
            report.contains("tools        compact: 4 tools, 2 KB of tool descriptions"),
            "{report}"
        );
        assert!(
            report.contains(
                "compact is the default: find_function, decompile, discover_tools, invoke_tool"
            ) && report.contains("discover_tools and call them with invoke_tool")
                && report.contains("rerun with --tools all (4 tools, 4 KB of tool descriptions"),
            "{report}"
        );
        let file = environment.home.join(".cursor").join("mcp.json");
        let tools_option = |file: &Path| {
            let arguments = read(file)["mcpServers"]["zword"]["args"].clone();
            let arguments = arguments.as_array().unwrap().clone();
            arguments[arguments.len() - 2..].to_vec()
        };
        assert_eq!(tools_option(&file), [json!("--tools"), json!("compact")]);

        let mut all = args(&[Client::Cursor]);
        all.tools = Some("all".to_owned());
        all.force = true;
        let (_, report) = run_quiet(&all, &environment);
        assert!(
            report.contains("tools        all: 4 tools, 4 KB") && !report.contains("rerun with"),
            "{report}"
        );
        assert_eq!(tools_option(&file), [json!("--tools"), json!("all")]);

        let mut core = args(&[Client::Cursor]);
        core.tools = Some("core".to_owned());
        core.force = true;
        let (_, report) = run_quiet(&core, &environment);
        assert!(
            report.contains("tools        core: 2 tools, 2 KB"),
            "{report}"
        );
        assert_eq!(tools_option(&file), [json!("--tools"), json!("core")]);

        // A misspelled list is refused before any file or directory exists.
        let other = Scratch::new("tools-refused");
        let untouched = super::tests::environment(&other.0, "linux");
        let mut wrong = args(&[Client::Cursor]);
        wrong.tools = Some("cores".to_owned());
        let mut out = Vec::new();
        let error = run(&wrong, &untouched, &catalog, &mut out).unwrap_err();
        assert!(format!("{error:#}").contains("--tools cores"), "{error:#}");
        assert!(!other.0.join("home").exists());
    }

    /// Each client's file in its own format, at its own place, with the
    /// absolute server path, store and import root, which setup creates.
    #[test]
    fn every_client_gets_its_own_file_and_format() {
        for os in ["linux", "macos", "windows"] {
            let scratch = Scratch::new(&format!("formats-{os}"));
            let environment = environment(&scratch.0, os);
            let (outcomes, report) = run_quiet(
                &args(&[
                    Client::ClaudeCode,
                    Client::ClaudeDesktop,
                    Client::Cursor,
                    Client::Pi,
                    Client::Antigravity,
                ]),
                &environment,
            );
            assert!(
                outcomes
                    .iter()
                    .all(|(_, outcome)| *outcome == Outcome::Written),
                "{report}"
            );
            let store = environment.home.join("zword").join("store");
            let samples = environment.home.join("zword").join("samples");
            assert!(store.is_dir() && samples.is_dir());
            let arguments = json!([
                "--store",
                store.to_string_lossy(),
                "--import-root",
                samples.to_string_lossy(),
                "--tools",
                "compact"
            ]);
            let command = json!(environment.executable.to_string_lossy());

            let code = read(&environment.current_dir.join(".mcp.json"));
            assert_eq!(
                code,
                json!({"mcpServers": {"zword": {"type": "stdio", "command": command, "args": arguments}}})
            );
            let desktop = match os {
                "windows" => scratch.0.join("appdata").join("Claude"),
                "macos" => environment.home.join("Library/Application Support/Claude"),
                _ => environment.home.join(".config").join("Claude"),
            }
            .join("claude_desktop_config.json");
            assert_eq!(
                read(&desktop),
                json!({"mcpServers": {"zword": {"command": command, "args": arguments}}})
            );
            assert_eq!(
                read(&environment.home.join(".cursor").join("mcp.json")),
                json!({"mcpServers": {"zword": {"command": command, "args": arguments}}})
            );
            assert_eq!(
                read(&environment.home.join(".pi").join("agent").join("mcp.json")),
                json!({"mcpServers": {"zword": {"command": command, "args": arguments}}})
            );
            assert_eq!(
                read(
                    &environment
                        .home
                        .join(".gemini")
                        .join("config")
                        .join("mcp_config.json")
                ),
                json!({"mcpServers": {"zword": {"command": command, "args": arguments}}})
            );
            assert!(
                report.contains("claude mcp add --scope user zword --"),
                "{report}"
            );
            assert!(
                report.contains("Pi reads") && report.contains(".pi/mcp.json"),
                "{report}"
            );
            assert!(
                report.contains("Antigravity reads") && report.contains(".agents/mcp_config.json"),
                "{report}"
            );
        }
    }

    /// Pi writes to the agent directory from PI_CODING_AGENT_DIR or
    /// ~/.pi/agent, with no "type", and is found by ~/.pi alone.
    #[test]
    fn pi_uses_its_agent_directory() {
        let scratch = Scratch::new("pi");
        let mut environment = environment(&scratch.0, "linux");
        environment.pi_agent_dir = Some(scratch.0.join("elsewhere"));
        let (outcomes, report) = run_quiet(&args(&[]), &environment);
        assert_eq!(outcomes, [(Client::Pi, Outcome::Written)], "{report}");
        let entry = read(&scratch.0.join("elsewhere").join("mcp.json"));
        assert_eq!(
            entry["mcpServers"]["zword"]["command"],
            json!(environment.executable.to_string_lossy())
        );
        assert!(
            entry["mcpServers"]["zword"].get("type").is_none(),
            "Pi infers stdio from command: {entry}"
        );
        assert!(!environment.home.join(".pi").exists());

        let plain = Scratch::new("pi-default");
        let plain_environment = super::tests::environment(&plain.0, "linux");
        fs::create_dir_all(plain.0.join("home").join(".pi")).unwrap();
        let (outcomes, report) = run_quiet(&args(&[]), &plain_environment);
        assert_eq!(outcomes, [(Client::Pi, Outcome::Written)], "{report}");
        assert!(
            plain
                .0
                .join("home")
                .join(".pi")
                .join("agent")
                .join("mcp.json")
                .is_file(),
            "{report}"
        );

        // A leading ~ is the home directory, as Pi reads the variable.
        let tilde = Scratch::new("pi-tilde");
        let mut tilde_environment = super::tests::environment(&tilde.0, "linux");
        tilde_environment.pi_agent_dir = Some(PathBuf::from("~").join("pi-agent"));
        let (outcomes, report) = run_quiet(&args(&[]), &tilde_environment);
        assert_eq!(outcomes, [(Client::Pi, Outcome::Written)], "{report}");
        assert!(
            tilde_environment
                .home
                .join("pi-agent")
                .join("mcp.json")
                .is_file(),
            "{report}"
        );
        assert!(!tilde_environment.current_dir.join("~").exists());
    }

    /// Antigravity writes ~/.gemini/config/mcp_config.json without "type",
    /// detects ~/.gemini/config, ~/.gemini/antigravity or ~/.gemini/antigravity-cli,
    /// and ignores a bare ~/.gemini directory.
    #[test]
    fn antigravity_uses_global_gemini_config_and_ignores_bare_gemini_dir() {
        let bare = Scratch::new("ag-bare");
        let bare_env = environment(&bare.0, "linux");
        fs::create_dir_all(bare_env.home.join(".gemini")).unwrap();
        let (outcomes, report) = run_quiet(&args(&[]), &bare_env);
        assert!(outcomes.is_empty(), "{report}");
        assert!(!bare_env.home.join(".gemini").join("config").exists());

        for marker in ["antigravity", "antigravity-cli"] {
            let scratch = Scratch::new(&format!("ag-{marker}"));
            let env = environment(&scratch.0, "windows");
            fs::create_dir_all(env.home.join(".gemini").join(marker)).unwrap();
            let (outcomes, report) = run_quiet(&args(&[]), &env);
            assert_eq!(
                outcomes,
                [(Client::Antigravity, Outcome::Written)],
                "{report}"
            );
            let file = env
                .home
                .join(".gemini")
                .join("config")
                .join("mcp_config.json");
            let entry = read(&file);
            assert_eq!(
                entry["mcpServers"]["zword"]["command"],
                json!(env.executable.to_string_lossy())
            );
            assert!(
                entry["mcpServers"]["zword"].get("type").is_none(),
                "Antigravity infers stdio from command: {entry}"
            );
        }

        let existing = Scratch::new("ag-existing");
        let env = environment(&existing.0, "linux");
        let file = env
            .home
            .join(".gemini")
            .join("config")
            .join("mcp_config.json");
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(
            &file,
            serde_json::to_vec(&json!({
                "mcpServers": {
                    "other": {"url": "https://example.com/mcp"}
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let (outcomes, report) = run_quiet(&args(&[]), &env);
        assert_eq!(
            outcomes,
            [(Client::Antigravity, Outcome::Written)],
            "{report}"
        );
        let now = read(&file);
        assert_eq!(
            now["mcpServers"]["other"],
            json!({"url": "https://example.com/mcp"})
        );
        assert_eq!(
            now["mcpServers"]["zword"]["command"],
            json!(env.executable.to_string_lossy())
        );
    }

    /// Other servers and settings stay; a second run changes nothing; an
    /// entry that differs is kept without --force and replaced with it,
    /// with the previous file backed up.
    #[test]
    fn existing_entries_are_kept_unless_forced() {
        let scratch = Scratch::new("existing");
        let environment = environment(&scratch.0, "linux");
        let file = environment.home.join(".cursor").join("mcp.json");
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        let theirs = json!({
            "theme": "dark",
            "mcpServers": {
                "other": {"command": "/usr/bin/other", "args": []},
                "zword": {"command": "/old/zword-mcp", "args": ["--store", "/old"]},
            },
        });
        fs::write(&file, serde_json::to_vec(&theirs).unwrap()).unwrap();

        // Detected without --client: ~/.cursor exists.
        let (outcomes, report) = run_quiet(&args(&[]), &environment);
        assert_eq!(outcomes, vec![(Client::Cursor, Outcome::Kept)], "{report}");
        assert_eq!(
            read(&file),
            theirs,
            "a kept entry leaves the file as it was"
        );
        assert!(report.contains("--force"), "{report}");

        let mut forced = args(&[Client::Cursor]);
        forced.force = true;
        let (outcomes, report) = run_quiet(&forced, &environment);
        assert_eq!(
            outcomes,
            vec![(Client::Cursor, Outcome::Written)],
            "{report}"
        );
        let now = read(&file);
        assert_eq!(now["theme"], "dark");
        assert_eq!(now["mcpServers"]["other"], theirs["mcpServers"]["other"]);
        assert_eq!(
            now["mcpServers"]["zword"]["command"],
            json!(environment.executable.to_string_lossy())
        );
        let backup = file.with_file_name("mcp.json.zword-backup");
        assert_eq!(read(&backup), theirs);

        let (outcomes, _) = run_quiet(&forced, &environment);
        assert_eq!(outcomes, vec![(Client::Cursor, Outcome::Unchanged)]);
    }

    /// --print writes no file and creates no directory.
    #[test]
    fn print_is_a_dry_run() {
        let scratch = Scratch::new("print");
        let environment = environment(&scratch.0, "windows");
        let mut dry = args(&[
            Client::ClaudeCode,
            Client::ClaudeDesktop,
            Client::Cursor,
            Client::Pi,
            Client::Antigravity,
        ]);
        dry.print = true;
        dry.tools = Some("core".to_owned());
        let (outcomes, report) = run_quiet(&dry, &environment);
        assert!(
            outcomes
                .iter()
                .all(|(_, outcome)| *outcome == Outcome::Written)
        );
        assert!(report.contains("would add entry zword"), "{report}");
        assert!(report.contains("(would be created)"), "{report}");
        assert!(report.contains("--tools core"), "{report}");
        assert!(!scratch.0.join("home").exists(), "{report}");
        assert!(!scratch.0.join("appdata").exists());
        assert!(!scratch.0.join("project").join(".mcp.json").exists());
    }

    /// A store location the server would refuse stops setup with the
    /// server's own message before any client file is written; --print
    /// shows it and goes on. Notes of the check are printed, and a trusted
    /// SID given to setup is written into the entry.
    #[test]
    fn a_refused_store_location_is_reported_before_any_client_is_configured() {
        let scratch = Scratch::new("store-check");
        let mut environment = environment(&scratch.0, "windows");
        environment.store_check =
            |store| anyhow::bail!("REFUSED {} icacls /remove", store.display());
        let wanted = args(&[Client::Cursor]);
        let mut report = Vec::new();
        let error = run(&wanted, &environment, &catalog, &mut report).unwrap_err();
        let message = format!("{error:#}");
        let store = scratch.0.join("home").join("zword").join("store");
        assert!(
            message.contains(&format!("REFUSED {} icacls /remove", store.display())),
            "{message}"
        );
        assert!(message.contains("no client was configured"), "{message}");
        assert!(
            !scratch
                .0
                .join("home")
                .join(".cursor")
                .join("mcp.json")
                .exists()
        );

        let mut dry = wanted.clone();
        dry.print = true;
        let (_, report) = run_quiet(&dry, &environment);
        assert!(
            report.contains("would refuse this store location"),
            "{report}"
        );
        assert!(report.contains("icacls /remove"), "{report}");

        environment.store_check = |_| Ok(vec!["entry for S-1-5-21-1-2-3-4 ignored".to_owned()]);
        let mut trusted = wanted.clone();
        trusted.strict_path_trust = true;
        trusted.trust_windows_sid = vec!["S-1-5-21-9-8-7-1001".to_owned()];
        let (outcomes, report) = run_quiet(&trusted, &environment);
        assert_eq!(outcomes, [(Client::Cursor, Outcome::Written)]);
        assert!(
            report.contains("note: entry for S-1-5-21-1-2-3-4 ignored"),
            "{report}"
        );
        let entry = read(&scratch.0.join("home").join(".cursor").join("mcp.json"));
        let arguments = entry["mcpServers"]["zword"]["args"].to_string();
        assert!(
            arguments.contains(r#""--trust-windows-sid","S-1-5-21-9-8-7-1001""#),
            "{arguments}"
        );
        // The entry starts the server in the mode setup checked with.
        assert!(
            arguments.contains(r#""--strict-path-trust""#),
            "{arguments}"
        );
    }

    /// A file that is not JSON, or whose mcpServers is not an object, is
    /// reported and left alone; the other clients are still configured.
    #[test]
    fn malformed_files_are_not_rewritten() {
        let scratch = Scratch::new("malformed");
        let environment = environment(&scratch.0, "linux");
        let cursor = environment.home.join(".cursor").join("mcp.json");
        fs::create_dir_all(cursor.parent().unwrap()).unwrap();
        fs::write(&cursor, b"{ not json").unwrap();
        let desktop = environment
            .home
            .join(".config")
            .join("Claude")
            .join("claude_desktop_config.json");
        fs::create_dir_all(desktop.parent().unwrap()).unwrap();
        fs::write(&desktop, br#"{"mcpServers": []}"#).unwrap();
        let (outcomes, report) = run_quiet(
            &args(&[Client::Cursor, Client::ClaudeDesktop, Client::ClaudeCode]),
            &environment,
        );
        assert!(
            matches!(outcomes[0], (Client::Cursor, Outcome::Failed(_))),
            "{report}"
        );
        assert!(
            matches!(outcomes[1], (Client::ClaudeDesktop, Outcome::Failed(_))),
            "{report}"
        );
        assert_eq!(outcomes[2], (Client::ClaudeCode, Outcome::Written));
        assert_eq!(fs::read(&cursor).unwrap(), b"{ not json");
        assert_eq!(fs::read(&desktop).unwrap(), br#"{"mcpServers": []}"#);
        assert!(report.contains("not valid JSON"), "{report}");
    }

    /// With no client installed and none named, nothing is written and the
    /// entry is printed for manual setup. Relative paths become absolute.
    #[test]
    fn no_client_prints_the_entry() {
        let scratch = Scratch::new("none");
        let environment = environment(&scratch.0, "linux");
        let mut chosen = args(&[]);
        chosen.store = Some(PathBuf::from("rel-store"));
        let (outcomes, report) = run_quiet(&chosen, &environment);
        assert!(outcomes.is_empty());
        assert!(report.contains("No Claude Code"), "{report}");
        let store = environment.current_dir.join("rel-store");
        assert!(store.is_dir());
        assert!(
            report.contains("rel-store") && store.is_absolute(),
            "{report}"
        );
        assert!(!environment.home.join(".cursor").exists());
    }
}
