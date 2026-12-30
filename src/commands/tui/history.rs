//! One merged tree of all snapshots, with the versions of each entry
use std::{
    collections::{BTreeMap, HashMap},
    ffi::{OsStr, OsString},
    hash::Hash,
    path::{Component, Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::Result;
use crossterm::event::{Event, KeyCode, KeyEventKind};
use itertools::Itertools;
use jiff::{Timestamp, tz::TimeZone};
use ratatui::{
    prelude::*,
    widgets::{Block, Borders, Paragraph},
};
use rustic_core::{
    TreeId,
    repofile::{Node, SnapshotFile, Tree},
};
use similar::TextDiff;
use style::palette::tailwind;

use crate::{
    commands::tui::{
        restore::Restore,
        widgets::{
            Draw, PopUpInput, PopUpPrompt, PopUpText, ProcessEvent, PromptResult, SelectTable,
            TextInputResult, WithBlock, popup_prompt, popup_scrollable_text, popup_text,
        },
    },
    helpers::bytes_size_to_string,
    repository::IndexedRepo,
};

const MAX_TEXT_SIZE: u64 = 1_000_000;

const DELETED_COLOR: Color = tailwind::RED.c400;

const MAX_READERS: usize = 16;
const SLOW_READ: Duration = Duration::from_millis(150);

const INFO_TEXT: &str = "(Esc) quit | (Enter) open | (Backspace) back | (Tab) switch pane | (v) view | (d) diff | (r) restore | (?) help";

const HELP_TEXT: &str = r"
The left pane merges the content of a folder over all snapshots.
The right pane lists the distinct versions of the selected entry, newest first.
Deleted entries are those which are missing in the newest snapshot.

      Enter : enter folder / go to the versions of a file
  Backspace : back to the files / to the parent folder
        Tab : switch pane
          v : view the selected version (text files only, up to 1MB)
          d : diff the selected version with the previous one
          r : restore the selected version
      q,Esc : exit
          ? : show this help page
 ";

/// Distinct content of an entry, with the indices of the snapshots which contain it
#[derive(Debug)]
struct Version {
    node: Node,
    snapshots: Vec<usize>,
}

#[derive(Debug)]
struct Entry {
    name: OsString,
    is_dir: bool,
    versions: Vec<Version>,
}

impl Entry {
    fn is_deleted(&self) -> bool {
        !self.versions.iter().any(|v| v.snapshots.contains(&0))
    }
}

fn same_content(a: &Node, b: &Node) -> bool {
    a.node_type == b.node_type && a.content == b.content && a.subtree == b.subtree
}

/// Merges the trees of a folder, given newest snapshot first; `None` if a snapshot doesn't have it
fn merge_trees(trees: &[Option<&Tree>]) -> Vec<Entry> {
    let mut entries: BTreeMap<_, Vec<Version>> = BTreeMap::new();
    for (idx, tree) in trees.iter().enumerate() {
        for node in tree.iter().flat_map(|tree| &tree.nodes) {
            let folders_first = !node.is_dir();
            let versions = entries
                .entry((folders_first, node.name().into_owned()))
                .or_default();
            match versions.iter_mut().find(|v| same_content(&v.node, node)) {
                Some(version) => version.snapshots.push(idx),
                None => versions.push(Version {
                    node: node.clone(),
                    snapshots: vec![idx],
                }),
            }
        }
    }
    entries
        .into_iter()
        .map(|((is_file, name), versions)| Entry {
            name,
            is_dir: !is_file,
            versions,
        })
        .collect()
}

/// Calls `read` for all keys in parallel, and `on_wait` with the number of results so far when this is slow
fn read_parallel<K: Copy + Eq + Hash + Sync, V: Send>(
    keys: &[K],
    read: impl Fn(&K) -> Result<V> + Sync,
    mut on_wait: impl FnMut(usize),
) -> Result<HashMap<K, V>> {
    let start = Instant::now();
    let next = AtomicUsize::new(0);
    let (sender, receiver) = mpsc::channel();
    thread::scope(|scope| {
        for _ in 0..keys.len().min(MAX_READERS) {
            let sender = sender.clone();
            let (next, read) = (&next, &read);
            _ = scope.spawn(move || {
                while let Some(idx) = Some(next.fetch_add(1, Ordering::Relaxed))
                    && idx < keys.len()
                    && sender.send((idx, read(&keys[idx]))).is_ok()
                {}
            });
        }
        // the receiver must be dropped on errors, such that the readers stop
        let receiver = receiver;
        let mut values = HashMap::new();
        while values.len() < keys.len() {
            match receiver.recv_timeout(SLOW_READ.saturating_sub(start.elapsed())) {
                Ok((idx, value)) => _ = values.insert(keys[idx], value?),
                Err(_) => {
                    on_wait(values.len());
                    let (idx, value) = receiver.recv()?;
                    _ = values.insert(keys[idx], value?);
                }
            }
        }
        if start.elapsed() > SLOW_READ {
            on_wait(values.len());
        }
        Ok(values)
    })
}

/// `notes.md` -> `notes.2026-12-28_091706.md`, to not restore over the current file by default
fn restore_name(name: &OsStr, time: &str) -> String {
    let path = Path::new(name);
    let stem = path.file_stem().unwrap_or(name).to_string_lossy();
    path.extension().map_or_else(
        || format!("{stem}.{time}"),
        |ext| format!("{stem}.{time}.{}", ext.to_string_lossy()),
    )
}

fn local_time(time: Option<Timestamp>, format: &str) -> String {
    time.map_or_else(
        || "?".to_string(),
        |t| {
            t.to_zoned_datetime(TimeZone::system())
                .strftime(format)
                .to_string()
        },
    )
}

enum CurrentScreen<'a> {
    Browse,
    Message(PopUpText),
    ShowText(Box<PopUpInput>),
    Restore(Box<Restore<'a>>),
    PromptExit(PopUpPrompt),
}

type SnapshotTrees = Vec<Option<TreeId>>;

pub struct History<'a> {
    current_screen: CurrentScreen<'a>,
    repo: &'a IndexedRepo,
    snapshots: Vec<SnapshotFile>,
    path: PathBuf,
    trees: SnapshotTrees,
    parents: Vec<(SnapshotTrees, usize)>,
    entries: Vec<Entry>,
    entry_table: WithBlock<SelectTable>,
    version_table: WithBlock<SelectTable>,
    in_versions: bool,
}

impl<'a> History<'a> {
    pub fn new(
        repo: &'a IndexedRepo,
        mut snapshots: Vec<SnapshotFile>,
        path: Option<&Path>,
    ) -> Result<Self> {
        snapshots.sort_unstable_by(|a, b| b.cmp(a));
        let table = |header: &[&'static str]| {
            WithBlock::new(
                SelectTable::new(header.iter().copied().map(Text::from).collect()),
                Block::new(),
            )
        };
        let mut app = Self {
            current_screen: CurrentScreen::Browse,
            repo,
            trees: snapshots.iter().map(|sn| Some(sn.tree)).collect(),
            snapshots,
            path: PathBuf::from("/"),
            parents: Vec::new(),
            entries: Vec::new(),
            entry_table: table(&["Name", "Versions", "Newest", "Status"]),
            version_table: table(&["Modified", "Size", "Snapshots", "Newest snapshot"]),
            in_versions: false,
        };
        let trees = app.trees.clone();
        let entries = app.read_entries(&trees)?;
        app.show(trees, entries, 0);
        if let Some(path) = path {
            app.goto(path)?;
        } else {
            while let [entry] = app.entries.as_slice()
                && entry.is_dir
            {
                app.enter()?;
            }
        }
        Ok(app)
    }

    fn read_entries(&self, trees: &SnapshotTrees) -> Result<Vec<Entry>> {
        let ids: Vec<_> = trees.iter().flatten().copied().unique().collect();
        let mut progress = None;
        let by_id = read_parallel(
            &ids,
            |id| Ok(self.repo.get_tree(id)?),
            |done| {
                let (progress, shown) = progress.get_or_insert_with(|| {
                    let progress = self.repo.progress_counter("loading folder...");
                    progress.set_length(ids.len() as u64);
                    (progress, 0)
                });
                progress.inc((done - *shown) as u64);
                *shown = done;
            },
        )?;
        let by_snapshot: Vec<_> = trees
            .iter()
            .map(|id| id.and_then(|id| by_id.get(&id)))
            .collect();
        Ok(merge_trees(&by_snapshot))
    }

    fn show(&mut self, trees: SnapshotTrees, entries: Vec<Entry>, selected: usize) {
        self.trees = trees;
        self.entries = entries;
        self.in_versions = false;

        let rows = self
            .entries
            .iter()
            .map(|entry| {
                let name = entry.name.to_string_lossy();
                let (status, style) = if entry.is_deleted() {
                    ("deleted", Style::new().fg(DELETED_COLOR))
                } else {
                    ("", Style::new())
                };
                [
                    if entry.is_dir {
                        format!("{name}/")
                    } else {
                        name.to_string()
                    },
                    entry.versions.len().to_string(),
                    local_time(entry.versions[0].node.meta.mtime, "%Y-%m-%d %H:%M"),
                    status.to_string(),
                ]
                .into_iter()
                .map(|text| Text::styled(text, style))
                .collect()
            })
            .collect();
        self.entry_table.widget.set_content(rows, 1);
        if self.entries.is_empty() {
            self.entry_table.widget.select(None);
        } else {
            self.entry_table.widget.set_to(selected);
        }
        self.update_versions();
    }

    fn update_versions(&mut self) {
        let rows: Vec<_> = self
            .selected_entry()
            .into_iter()
            .flat_map(|entry| &entry.versions)
            .map(|version| {
                let snapshot = &self.snapshots[version.snapshots[0]];
                [
                    local_time(version.node.meta.mtime, "%Y-%m-%d %H:%M:%S"),
                    if version.node.is_file() {
                        bytes_size_to_string(version.node.meta.size)
                    } else {
                        String::new()
                    },
                    version.snapshots.len().to_string(),
                    format!(
                        "{} {}",
                        snapshot.id,
                        snapshot.time.strftime("%Y-%m-%d %H:%M")
                    ),
                ]
                .into_iter()
                .map(Text::from)
                .collect()
            })
            .collect();
        let empty = rows.is_empty();
        self.version_table.widget.set_content(rows, 1);
        if empty {
            self.version_table.widget.select(None);
        } else {
            self.version_table.widget.set_to(0);
        }
    }

    fn selected_entry(&self) -> Option<&Entry> {
        self.entries.get(self.entry_table.widget.selected()?)
    }

    fn selected_version(&self) -> Option<(&Entry, usize)> {
        Some((
            self.selected_entry()?,
            self.version_table.widget.selected()?,
        ))
    }

    fn enter(&mut self) -> Result<()> {
        let Some(entry) = self.selected_entry() else {
            return Ok(());
        };
        if !entry.is_dir {
            self.in_versions = true;
            return Ok(());
        }
        let mut trees = vec![None; self.snapshots.len()];
        for version in &entry.versions {
            for &idx in &version.snapshots {
                trees[idx] = version.node.subtree;
            }
        }
        let name = entry.name.clone();
        let entries = self.read_entries(&trees)?;
        self.path.push(name);
        let selected = self.entry_table.widget.selected().unwrap_or_default();
        self.parents
            .push((std::mem::take(&mut self.trees), selected));
        self.show(trees, entries, 0);
        Ok(())
    }

    fn goback(&mut self) -> Result<()> {
        if self.in_versions {
            self.in_versions = false;
        } else if let Some((trees, selected)) = self.parents.last().cloned() {
            let entries = self.read_entries(&trees)?;
            _ = self.parents.pop();
            _ = self.path.pop();
            self.show(trees, entries, selected);
        }
        Ok(())
    }

    fn goto(&mut self, path: &Path) -> Result<()> {
        for component in path.components() {
            if let Component::Normal(name) = component {
                let idx = self
                    .entries
                    .iter()
                    .position(|entry| entry.name == name)
                    .ok_or_else(|| anyhow::anyhow!("no snapshot has {}", path.display()))?;
                self.entry_table.widget.set_to(idx);
                self.update_versions();
                self.enter()?;
            }
        }
        Ok(())
    }

    fn read_text(&self, node: &Node) -> Result<Option<String>> {
        // reading is not supported on cold repositories
        if !node.is_file()
            || node.meta.size > MAX_TEXT_SIZE
            || self.repo.config().is_hot == Some(true)
        {
            return Ok(None);
        }
        let data = self
            .repo
            .open_file(node)?
            .read_at(self.repo, 0, node.meta.size.try_into()?)?;
        Ok(String::from_utf8(data.to_vec()).ok())
    }

    fn view(&self) -> Result<Option<CurrentScreen<'a>>> {
        let Some((entry, idx)) = self.selected_version() else {
            return Ok(None);
        };
        let node = &entry.versions[idx].node;
        Ok(Some(self.read_text(node)?.map_or_else(
            || message("view", "only text files up to 1MB can be viewed"),
            |text| show_text(self.source(entry, idx), &text),
        )))
    }

    fn diff(&self) -> Result<Option<CurrentScreen<'a>>> {
        let Some((entry, idx)) = self.selected_version() else {
            return Ok(None);
        };
        let Some(older) = entry.versions.get(idx + 1) else {
            return Ok(Some(message("diff", "this is the oldest version")));
        };
        let (Some(old), Some(new)) = (
            self.read_text(&older.node)?,
            self.read_text(&entry.versions[idx].node)?,
        ) else {
            return Ok(Some(message(
                "diff",
                "only text files up to 1MB can be compared",
            )));
        };
        let diff = TextDiff::from_lines(&old, &new)
            .unified_diff()
            .header(&self.source(entry, idx + 1), &self.source(entry, idx))
            .to_string();
        Ok(Some(show_text(
            format!("diff {}", entry.name.to_string_lossy()),
            &diff,
        )))
    }

    fn restore(&self) -> Option<CurrentScreen<'a>> {
        let (entry, idx) = self.selected_version()?;
        let node = &entry.versions[idx].node;
        let target = restore_name(&entry.name, &local_time(node.meta.mtime, "%Y-%m-%d_%H%M%S"));
        Some(CurrentScreen::Restore(Box::new(Restore::new(
            self.repo,
            node.clone(),
            self.source(entry, idx),
            &target,
        ))))
    }

    fn handle(&mut self, event: Event) -> Result<bool> {
        use KeyCode::{Backspace, Char, Enter, Esc, Left, Right, Tab};
        let done = match &mut self.current_screen {
            CurrentScreen::Browse => {
                let Event::Key(key) = event else {
                    return Ok(false);
                };
                if key.kind != KeyEventKind::Press {
                    return Ok(false);
                }
                let screen = match key.code {
                    Enter | Right => {
                        self.enter()?;
                        None
                    }
                    Backspace | Left => {
                        self.goback()?;
                        None
                    }
                    Tab => {
                        self.in_versions = !self.in_versions;
                        None
                    }
                    Esc | Char('q') => Some(CurrentScreen::PromptExit(popup_prompt(
                        "exit rustic",
                        "do you want to exit? (y/n)".into(),
                    ))),
                    Char('?') => Some(message("help", HELP_TEXT)),
                    Char('v') => self.view()?,
                    Char('d') => self.diff()?,
                    Char('r') => self.restore(),
                    _ if self.in_versions => {
                        self.version_table.input(event);
                        None
                    }
                    _ => {
                        self.entry_table.input(event);
                        self.update_versions();
                        None
                    }
                };
                if let Some(screen) = screen {
                    self.current_screen = screen;
                }
                false
            }
            CurrentScreen::Message(_) => {
                matches!(event, Event::Key(key) if key.kind == KeyEventKind::Press)
            }
            CurrentScreen::ShowText(text) => !matches!(text.input(event), TextInputResult::None),
            CurrentScreen::Restore(restore) => restore.input(event)?,
            CurrentScreen::PromptExit(prompt) => match prompt.input(event) {
                PromptResult::Ok => return Ok(true),
                PromptResult::Cancel => true,
                PromptResult::None => false,
            },
        };
        if done {
            self.current_screen = CurrentScreen::Browse;
        }
        Ok(false)
    }

    fn source(&self, entry: &Entry, idx: usize) -> String {
        let snapshot = &self.snapshots[entry.versions[idx].snapshots[0]];
        format!("{}:{}", snapshot.id, self.path.join(&entry.name).display())
    }
}

fn message(title: &'static str, text: &'static str) -> CurrentScreen<'static> {
    CurrentScreen::Message(popup_text(title, text.into()))
}

fn show_text(title: String, text: &str) -> CurrentScreen<'static> {
    let lines = (text.lines().count() + 1).min(40).try_into().unwrap();
    CurrentScreen::ShowText(Box::new(popup_scrollable_text(title, text, lines)))
}

impl ProcessEvent for History<'_> {
    type Result = Result<bool>;
    fn input(&mut self, event: Event) -> Result<bool> {
        self.handle(event).or_else(|err| {
            self.current_screen = show_text("error".to_string(), &err.to_string());
            Ok(false)
        })
    }
}

impl Draw for History<'_> {
    fn draw(&mut self, area: Rect, f: &mut Frame<'_>) {
        let rows = Layout::vertical([Constraint::Min(0), Constraint::Length(1)]).split(area);
        let panes = Layout::horizontal([Constraint::Percentage(55), Constraint::Percentage(45)])
            .split(rows[0]);

        let block = |title: String, focus: bool| {
            let color = if focus {
                tailwind::BLUE.c400
            } else {
                tailwind::SLATE.c600
            };
            Block::new()
                .borders(Borders::ALL)
                .border_style(Style::new().fg(color))
                .title(title)
        };
        let versions_title = self.selected_entry().map_or_else(String::new, |entry| {
            format!("versions of {}", entry.name.to_string_lossy())
        });
        self.entry_table.block = block(self.path.display().to_string(), !self.in_versions)
            .title_bottom(self.snapshots.first().map_or_else(
                || "no snapshots".to_string(),
                |newest| {
                    format!(
                        "{} snapshots, newest {}",
                        self.snapshots.len(),
                        newest.time.strftime("%Y-%m-%d %H:%M")
                    )
                },
            ));
        self.version_table.block = block(versions_title, self.in_versions);
        self.entry_table.draw(panes[0], f);
        self.version_table.draw(panes[1], f);

        let footer = Paragraph::new(Line::from(INFO_TEXT))
            .style(
                Style::new()
                    .fg(tailwind::SLATE.c200)
                    .bg(tailwind::SLATE.c950),
            )
            .centered();
        f.render_widget(footer, rows[1]);

        match &mut self.current_screen {
            CurrentScreen::Browse => {}
            CurrentScreen::Message(popup) => popup.draw(area, f),
            CurrentScreen::ShowText(popup) => popup.draw(area, f),
            CurrentScreen::Restore(restore) => restore.draw(area, f),
            CurrentScreen::PromptExit(popup) => popup.draw(area, f),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::tui::ls::tests::get_test_repo;
    use ratatui::backend::TestBackend;
    use rustic_core::{
        DataId,
        repofile::{Metadata, NodeType},
    };
    use std::thread::sleep;

    fn file(name: &str, content: u8) -> Node {
        let mut node = Node::new_node(OsStr::new(name), NodeType::File, Metadata::default());
        node.content = Some(vec![format!("{content:064x}").parse::<DataId>().unwrap()]);
        node
    }

    fn dir(name: &str, subtree: u8) -> Node {
        let mut node = Node::new_node(OsStr::new(name), NodeType::Dir, Metadata::default());
        node.subtree = Some(format!("{subtree:064x}").parse::<TreeId>().unwrap());
        node
    }

    fn merge(trees: Vec<Option<Vec<Node>>>) -> Vec<Entry> {
        let trees: Vec<_> = trees
            .into_iter()
            .map(|nodes| nodes.map(|nodes| Tree { nodes }))
            .collect();
        merge_trees(&trees.iter().map(Option::as_ref).collect::<Vec<_>>())
    }

    #[test]
    fn groups_snapshots_by_content() {
        let mut touched = file("a", 1);
        touched.meta.mtime = Some(Timestamp::UNIX_EPOCH);
        let entries = merge(vec![
            Some(vec![file("a", 2)]),
            Some(vec![touched]),
            Some(vec![file("a", 1)]),
        ]);
        let snapshots: Vec<_> = entries[0].versions.iter().map(|v| &v.snapshots).collect();
        assert_eq!(snapshots, [&vec![0], &vec![1, 2]]);
    }

    #[test]
    fn keeps_deleted_entries() {
        let entries = merge(vec![
            Some(vec![file("kept", 1)]),
            None,
            Some(vec![file("gone", 2), file("kept", 1)]),
        ]);
        let deleted: Vec<_> = entries
            .iter()
            .map(|e| (e.name.to_str().unwrap(), e.is_deleted()))
            .collect();
        assert_eq!(deleted, [("gone", true), ("kept", false)]);
    }

    #[test]
    fn lists_folders_first_and_separates_a_file_replaced_by_a_folder() {
        let entries = merge(vec![
            Some(vec![file("a", 1), dir("x", 3)]),
            Some(vec![file("x", 2)]),
        ]);
        let names: Vec<_> = entries
            .iter()
            .map(|e| (e.name.to_str().unwrap(), e.is_dir))
            .collect();
        assert_eq!(names, [("x", true), ("a", false), ("x", false)]);
    }

    #[test]
    fn reads_in_parallel_and_reports_a_slow_read() {
        let start = Instant::now();
        let mut reported = Vec::new();
        let read = |key: &usize| {
            sleep(Duration::from_millis(300));
            Ok(key * 2)
        };
        let values = read_parallel(&[1, 2, 3, 4], read, |done| reported.push(done)).unwrap();
        assert_eq!(values, HashMap::from([(1, 2), (2, 4), (3, 6), (4, 8)]));
        assert!(start.elapsed() < Duration::from_millis(900));
        assert_eq!(reported.first(), Some(&0));
        assert_eq!(reported.last(), Some(&4));
    }

    #[test]
    fn does_not_report_a_fast_read() {
        let values = read_parallel(&[1, 2], |key| Ok(*key), |_| panic!("not slow")).unwrap();
        assert_eq!(values.len(), 2);
    }

    #[test]
    fn returns_a_read_error() {
        let read = |key: &usize| {
            anyhow::ensure!(*key != 2, "broken");
            Ok(())
        };
        let err = read_parallel(&[1, 2, 3], read, |_| {}).unwrap_err();
        assert_eq!(err.to_string(), "broken");
    }

    #[test]
    fn shows_an_error_and_stays_in_the_folder() {
        let (_dir, repo) = get_test_repo();
        let snapshots = repo.get_all_snapshots().unwrap();
        let mut app = History::new(&repo, snapshots, None).unwrap();
        let (path, trees, parents) = (app.path.clone(), app.trees.clone(), app.parents.len());
        app.entries = merge(vec![Some(vec![dir("missing", 9)])]);

        let press = |code: KeyCode| Event::Key(code.into());
        assert!(!app.input(press(KeyCode::Enter)).unwrap());
        assert!(matches!(app.current_screen, CurrentScreen::ShowText(_)));
        assert_eq!(
            (&app.path, &app.trees, app.parents.len()),
            (&path, &trees, parents)
        );

        assert!(!app.input(press(KeyCode::Esc)).unwrap());
        assert!(matches!(app.current_screen, CurrentScreen::Browse));
    }

    #[test]
    fn highlights_deleted_entries_and_shows_the_newest_snapshot() {
        let (_dir, repo) = get_test_repo();
        let snapshots = repo.get_all_snapshots().unwrap();
        let mut app = History::new(&repo, snapshots, None).unwrap();
        let entries = merge(vec![
            Some(vec![file("kept", 1)]),
            Some(vec![file("gone", 2), file("kept", 1)]),
        ]);
        app.show(app.trees.clone(), entries, 1);

        let mut terminal = Terminal::new(TestBackend::new(150, 10)).unwrap();
        _ = terminal.draw(|f| app.draw(f.area(), f)).unwrap();
        let buffer = terminal.backend().buffer();
        let lines: Vec<String> = (0..10)
            .map(|y| (0..150).map(|x| buffer[(x, y)].symbol()).collect())
            .collect();

        assert!(lines[1].contains("Status"));
        assert!(lines[2].contains("gone") && lines[2].contains("deleted"));
        assert_eq!(buffer[(1, 2)].fg, DELETED_COLOR);
        assert_ne!(buffer[(1, 3)].fg, DELETED_COLOR);
        let newest = app.snapshots[0].time.strftime("%Y-%m-%d %H:%M").to_string();
        assert!(lines[8].contains(&format!("snapshots, newest {newest}")));
    }

    #[test]
    fn restore_name_keeps_the_extension() {
        assert_eq!(restore_name(OsStr::new("notes.md"), "T"), "notes.T.md");
        assert_eq!(restore_name(OsStr::new("folder"), "T"), "folder.T");
        assert_eq!(restore_name(OsStr::new(".zshrc"), "T"), ".zshrc.T");
    }
}
