"""Multi-folder annotation pooling: browse/annotate several source folders
in one tileclass session while keeping each folder's own annotation
sidecar file completely independent (see annotations.py's module
docstring for that file format) -- no merged store, no format change.

`PooledAnnotations` owns one `TileAnnotations` per pooled folder and
dispatches every per-tile call to the right one by matching the tile's
absolute path against each folder's root. It duck-types just enough of
`TileAnnotations`'s surface for `main_window.py`, `ManageCategoriesDialog`,
and `AnnotationStatsPanel` to use it as a drop-in replacement -- with one
deliberate difference: per-tile methods (`get`, `confidence`, `update`,
`update_with_confidence`) are keyed by *absolute path* rather than a
folder-relative one, since a bare relpath isn't unique across a pool
(`relpath()` here is the identity function for exactly this reason).

Folder-vocabulary operations (`add_category`, `remove_category`,
`rename_category`) propagate to *every* pooled folder, so the picker's
choices stay in sync and a folder later reopened on its own still has the
full vocabulary. Containers from one project share one `categories.tsv`
(see annotations.py), so these run once per vocabulary file rather than
once per pooled container. This assumes pooled folders are meant to share one
category vocabulary (design.md's stated use case: pooling experiments for
one consistent training run) -- if they don't, `categories()`'s union
still works, propagation on add/rename/remove is just slightly more
generous than "this one folder only".
"""

import os

from .annotations import TileAnnotations, normalized_category_key


class PooledAnnotations:
    def __init__(self, folders):
        self.folders = [os.path.normpath(os.path.abspath(f)) for f in folders]
        self._stores = {folder: TileAnnotations(folder) for folder in self.folders}

    # ------------------------------------------------------------------
    # Per-tile: keyed by absolute path (see module docstring)

    def relpath(self, abs_path):
        """Identity: the "key" this store uses for per-tile lookups is
        just the normalized absolute path -- see module docstring."""
        return os.path.normpath(os.path.abspath(abs_path))

    def _owner(self, key):
        owner = self._stores.get(os.path.dirname(key))
        if owner is not None:
            return owner
        best = None
        for folder in self.folders:
            if key == folder or key.startswith(folder + os.sep):
                if best is None or len(folder) > len(best):
                    best = folder
        if best is None:
            raise KeyError(f"{key!r} is not under any pooled folder: {self.folders}")
        return self._stores[best]

    def get(self, key, default=None):
        """`default` covers a known tile with no tag yet (ordinary
        dict.get semantics) -- a path outside every pooled folder is a
        caller bug (main_window.py only ever passes paths straight from
        the folders' own scan), so that still raises KeyError via
        `_owner` rather than silently returning `default` too."""
        owner = self._owner(key)
        return owner.get(owner.relpath(key), default)

    def confidence(self, key):
        owner = self._owner(key)
        return owner.confidence(owner.relpath(key))

    def update(self, items):
        """Batch-tag many absolute paths at once -- one save per pooled
        folder actually touched, not one save per tile (matches
        TileAnnotations.update's batching, just fanned out per owner)."""
        by_owner = {}
        for key, category in items:
            owner = self._owner(key)
            by_owner.setdefault(id(owner), (owner, []))[1].append(
                (owner.relpath(key), category)
            )
        for owner, pairs in by_owner.values():
            owner.update(pairs)

    def update_with_confidence(self, items):
        by_owner = {}
        for key, category, confidence in items:
            owner = self._owner(key)
            by_owner.setdefault(id(owner), (owner, []))[1].append(
                (owner.relpath(key), category, confidence)
            )
        for owner, triples in by_owner.values():
            owner.update_with_confidence(triples)

    def clear_unconfirmed(self):
        """Remove every unreviewed AI prediction across the whole pool,
        leaving human-confirmed tags untouched (see
        `TileAnnotations.clear_unconfirmed`). Returns the total number of
        tags removed."""
        return sum(store.clear_unconfirmed() for store in self._stores.values())

    def tagged_items(self):
        """Every (abs_path, category, confidence) currently tagged across
        the whole pool -- confidence is None for a human-set/confirmed
        tag, a [0, 1] float for an unreviewed AI prediction (see
        annotations.py). Mirrors `TileAnnotations.tagged_items()`, keyed
        by resolvable absolute path instead of a folder-scoped relpath --
        the training workflow needs paths that resolve outside whatever
        single pooled folder produced them."""
        items = []
        for folder, store in self._stores.items():
            for relpath, category in store.items():
                items.append((os.path.join(folder, relpath), category, store.confidence(relpath)))
        return items

    def values(self):
        for store in self._stores.values():
            yield from store.values()

    # ------------------------------------------------------------------
    # Folder vocabulary -- propagated to every pooled folder

    def categories(self):
        """Union of every pooled store's vocabulary, deduped case/whitespace
        -insensitively (see `normalized_category_key`) so e.g. one project's
        "two" and another's " two"/"Two" collapse into a single displayed
        entry -- whichever spelling is seen first. This is a display-level
        collapse only; the underlying sidecar files still hold whatever
        spelling was actually stored until `rename_category` is called on
        them (see `ManageCategoriesDialog`'s "Find Duplicates..." tool)."""
        seen, seen_keys = [], set()
        for store in self._stores.values():
            for name in store.categories():
                key = normalized_category_key(name)
                if key not in seen_keys:
                    seen.append(name)
                    seen_keys.add(key)
        return seen

    def raw_category_names(self):
        """Every category string across all pooled stores' vocabularies and
        in-use tags, *without* `categories()`'s case/whitespace collapsing --
        for `ManageCategoriesDialog`'s "Find Duplicates..." tool, which needs
        to see the divergence `categories()` now hides in order to fix it on
        disk."""
        names = set()
        for store in self._stores.values():
            names.update(store.categories())
            names.update(store.values())
        return sorted(names)

    def _vocab_owners(self):
        """One store per distinct vocabulary -- a project's shared
        `categories.tsv`, or a plain folder's own sidecar header."""
        owners = {}
        for store in self._stores.values():
            owners.setdefault(store.vocab_path or store.file_path, store)
        return list(owners.values())

    def reload(self):
        """Re-read every pooled sidecar (and shared vocabulary) from disk,
        for tags written meanwhile by another window -- e.g. a tile viewer
        opened on some of these tiles."""
        for store in self._stores.values():
            store.load()

    def _reload_all(self):
        """A vocabulary change went through one store per vocabulary file
        (and a rename rewrote sibling sidecars) behind the other stores'
        backs."""
        self.reload()

    def add_category(self, name):
        for store in self._vocab_owners():
            store.add_category(name)
        self._reload_all()

    def remove_category(self, name):
        for store in self._vocab_owners():
            store.remove_category(name)
        self._reload_all()

    def rename_category(self, old, new):
        for store in self._vocab_owners():
            store.rename_category(old, new)
        self._reload_all()

    def usage_count(self, name):
        return sum(store.usage_count(name) for store in self._vocab_owners())

    # ------------------------------------------------------------------
    # Display settings -- also propagated (pooled tiles are assumed to
    # share one channel-color convention; see module docstring)

    @property
    def channel_colors(self):
        merged = {}
        for folder in self.folders:
            merged.update(self._stores[folder].channel_colors)
        return merged

    def set_channel_colors(self, channel_colors):
        for store in self._stores.values():
            store.set_channel_colors(channel_colors)

    def display_settings(self, path=None):
        if path is not None:
            return self._owner(path).display_settings()
        settings = {}
        for store in self._stores.values():
            settings.update(store.display_settings())
        return settings

    def blackout_for(self, path):
        return self._owner(path).blackout

    def all_blackout(self, paths=()):
        stores = list(self._stores.values()) if not paths else [self._owner(p) for p in paths]
        return bool(stores) and all(store.blackout for store in stores)

    def set_blackout(self, enabled, paths=()):
        stores = self._stores.values() if not paths else {
            store.root_dir: store for store in map(self._owner, paths)
        }.values()
        for store in stores:
            store.set_blackout(enabled)

    def set_display_settings(self, states, *, changed=None):
        for store in self._stores.values():
            if changed is None:
                store.set_display_settings(states)
                continue
            store.load()
            merged = store.display_settings()
            for index in changed:
                if index in states:
                    merged[index] = states[index]
                else:
                    merged.pop(index, None)
            store.set_display_settings(merged)

    def reload_selected(self, paths):
        folders = {os.path.dirname(path) for path in paths}
        for folder in folders:
            self._owner(os.path.join(folder, "")).load()

    # ------------------------------------------------------------------

    @property
    def root_dir(self):
        """Single-folder case: that folder (matches TileAnnotations
        exactly). Pooled case: every pooled folder, newline-joined -- used
        only for the window's tooltip, so verbose is fine."""
        if len(self.folders) == 1:
            return self.folders[0]
        return "\n".join(self.folders)

    def label(self):
        """Short display string for the window title."""
        if len(self.folders) == 1:
            return os.path.basename(self.folders[0])
        return f"{len(self.folders)} pooled folders"
