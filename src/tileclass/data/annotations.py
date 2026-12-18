"""Per-container tile annotations: cell_id -> category name.

Persisted as a tab-delimited text file next to the `<fov_id>.tiles`
container, named `<fov_id>.txt`. Keys are tile refs relative to the
container (see tile_container.py), i.e. the cell_id.

Header lines (prefixed with "#", written before the relpath/category
data) carry folder-level settings so they don't need to be re-entered
every time the same folder is reopened:

    #categories\tCategoryA\tCategoryB\tCategoryC
    #channel_colors\t0=#ff8800:additive:1.0\t1=#00ff00:overlay:0.8

``#channel_display`` stores visibility and contrast alongside the color,
blend mode, and opacity that older files record in ``#channel_colors``. Only
channels overridden from the default need an entry, so it's sparse and
absent entirely for folders that never touched the Colors... panel.
Any other ``#`` line (e.g. the ``#dims`` line older versions wrote) is
ignored, and dropped on the next save.

For a `<fov_id>.tiles` container the category vocabulary is not kept in
that header but in one `categories.tsv` (one name per line, in number-key
order) shared by every container in the same folder -- i.e. one list per
project's `05_tiles/`, so number keys and colors mean the same category in
every FOV. Copying `categories.tsv` into another project's `05_tiles/`
reuses the same list there. The first time a container is loaded from a
folder without one, it's built from the union of every sibling sidecar's
old ``#categories`` header (or in-use names, for one without a header),
and `save()` then drops the per-container header. Renaming a category
rewrites the tags in every sibling sidecar, not just the open ones.

Any other folder (not a `.tiles` container) keeps its vocabulary in its
own ``#categories`` header, as above.

The category vocabulary is optional — if absent, `categories()` falls
back to whatever category names are actually in use (the original
behavior), so old annotation files without a header still round-trip.

A hand-typed ``#categories`` header doesn't need literal tab characters
— a comma- or space-separated list works too, e.g. ``#categories:
CategoryA, CategoryB, CategoryC``. See `_parse_categories_header`.

`TileAnnotations` is a `MutableMapping` of relpath -> category, so
editing/replacing entries uses plain dict idiom: `annotations[relpath]`,
`annotations[relpath] = category`, `del annotations[relpath]`,
`annotations.update({...})` for a batch tag (one save instead of one
save per entry), plus the free `Mapping` extras (`.get()`, `in`, `len()`,
`.items()`, ...).

A tag line optionally carries a 3rd tab-delimited column: the confidence
of an AI-predicted category that hasn't been reviewed by a human yet --

    fov_cell00017\tsingle\t0.923

Absent (2-column line) means either a human set the tag directly, or a
human has since confirmed/overridden an AI prediction -- every path
through `__setitem__`/`update()`/`__delitem__` (the "someone is directly
tagging this" API) drops any existing confidence for the relpaths it
touches. Only `update_with_confidence()` (used by auto-annotation) sets
one. This is how the two are told apart on reload, without a separate
sidecar file or a fourth "reviewed" state to track.

`clear_unconfirmed()` is the inverse of `update_with_confidence()`: it
drops every tag that still carries a confidence, leaving human-set tags
alone -- for wiping stale predictions from an older model before
re-running a newer one over the same folder.

Several writers can hold the same sidecar open at once (a tile viewer
subprocess, yeastprep's background "Run Inference on Pool", an embedding
lasso viewer), and `save()` rewrites the whole file. So every mutating
method re-reads the file first and applies only its own change on top --
otherwise a writer's stale in-memory copy would silently erase whatever
another writer saved since it loaded (e.g. human tags made while an
inference pass was running).
"""

import json
import os
from collections.abc import MutableMapping

# Tile refs used to end in `.tif` (`<fov>.tiles/<cell_id>.tif`); a sidecar
# still keyed that way is rewritten without it the first time it's loaded.
_LEGACY_SUFFIX = ".tif"

_CONTAINER_SUFFIX = ".tiles"
CATEGORIES_FILE_NAME = "categories.tsv"


def normalized_category_key(name):
    """Case/whitespace-insensitive identity for a category name -- shared by
    `TileAnnotations.add_category`, `PooledAnnotations.categories`, and
    `ManageCategoriesDialog`'s duplicate-detection, so all three agree on
    what counts as "the same category" instead of drifting independently
    (the concrete failure this prevents: pooling one project's "two" with
    another's " two" or "Two" as three distinct vocabulary entries)."""
    return name.strip().casefold()


class TileAnnotations(MutableMapping):
    """Category tags for a folder of images, backed by a text file."""

    def __init__(self, root_dir):
        self.root_dir = os.path.normpath(root_dir)
        self.file_path = self._annotation_file_path(self.root_dir)
        # Shared per-folder vocabulary file, or None to keep the vocabulary
        # in this sidecar's own `#categories` header (see module docstring).
        self.vocab_path = self._vocab_file_path(self.root_dir)
        self._sibling_vocab_checked = False
        self._categories = {}  # relpath -> category name
        self.confidences = {}  # relpath -> AI confidence, only if unreviewed
        self._category_vocab = []  # explicit predefined category list, if any
        self.channel_colors = {}  # channel_idx -> (color_hex, blend_mode, opacity)
        self.load()

    @staticmethod
    def _annotation_file_path(root_dir):
        parent = os.path.dirname(root_dir)
        name = os.path.basename(root_dir)
        if name.endswith(_CONTAINER_SUFFIX):
            # `<fov_id>.tiles` keeps its tags in `<fov_id>.txt`.
            name = name[: -len(_CONTAINER_SUFFIX)]
        if not name:
            # root_dir was the filesystem root; nothing to nest alongside.
            return os.path.join(root_dir, "pyvistra_annotations.txt")
        return os.path.join(parent, f"{name}.txt")

    @classmethod
    def source_paths(cls, root_dir):
        """The files `TileAnnotations(root_dir)` reads: its sidecar and, for
        a container, the project's shared vocabulary. Their mtimes/sizes say
        whether a copy loaded earlier is still current."""
        root_dir = os.path.normpath(root_dir)
        paths = [cls._annotation_file_path(root_dir)]
        vocab = cls._vocab_file_path(root_dir)
        if vocab is not None:
            paths.append(vocab)
        return paths

    @staticmethod
    def _vocab_file_path(root_dir):
        if not os.path.basename(root_dir).endswith(_CONTAINER_SUFFIX):
            return None
        return os.path.join(os.path.dirname(root_dir), CATEGORIES_FILE_NAME)

    def load(self):
        """(Re)load categories and header settings from the annotation file,
        if it exists, and the shared vocabulary file, if this store uses
        one."""
        self._categories.clear()
        self.confidences.clear()
        self._category_vocab = []
        self.channel_colors = {}
        self.channel_display = {}
        self.blackout = False
        migrated = False
        if os.path.exists(self.file_path):
            sidecar = self._parse_sidecar(self.file_path)
            self._categories.update(sidecar["tags"])
            self.confidences.update(sidecar["confidences"])
            self._category_vocab = sidecar["vocab"]
            self.channel_colors = sidecar["channel_colors"]
            self.channel_display = sidecar["channel_display"]
            self.blackout = sidecar["blackout"]
            migrated = sidecar["migrated"]
        if self.vocab_path is not None:
            # Before any save below, which drops this sidecar's header.
            self._category_vocab = self._load_shared_vocab()
        if migrated:
            self.save()

    @classmethod
    def _parse_sidecar(cls, file_path):
        """Read one sidecar file into its tags, confidences, ``#categories``
        header and ``#channel_colors`` settings; ``migrated`` says whether
        any legacy `.tif`-suffixed key was rewritten on the way."""
        result = {
            "tags": {},
            "confidences": {},
            "vocab": [],
            "channel_colors": {},
            "channel_display": {},
            "blackout": False,
            "migrated": False,
        }
        with open(file_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.rstrip("\n")
                if cls._is_categories_header(line):
                    result["vocab"] = cls._parse_categories_header(
                        line[len("#categories") :]
                    )
                    continue
                parts = line.split("\t")
                if parts[0] == "#blackout_outside_mask":
                    result["blackout"] = parts[1:] == ["1"]
                    continue
                if parts[0] == "#channel_colors":
                    result["channel_colors"] = cls._parse_channel_colors(parts[1:])
                    continue
                if parts[0] == "#channel_display" and len(parts) == 2:
                    from .channel_state import ChannelState

                    try:
                        values = json.loads(parts[1])
                        for index, fields in values.items():
                            result["channel_display"][int(index)] = ChannelState.from_saved(fields)
                    except (AttributeError, ValueError, TypeError):
                        pass
                    continue
                if line.startswith("#"):
                    continue
                if len(parts) not in (2, 3) or not parts[0]:
                    continue
                relpath, category = parts[0], parts[1]
                if relpath.endswith(_LEGACY_SUFFIX):
                    relpath = relpath[: -len(_LEGACY_SUFFIX)]
                    result["migrated"] = True
                result["tags"][relpath] = category
                if len(parts) == 3:
                    try:
                        result["confidences"][relpath] = float(parts[2])
                    except ValueError:
                        pass
        return result

    # --- Shared vocabulary file (`.tiles` containers only) ---

    def _sibling_roots(self):
        """Every `.tiles` container in this store's folder, this one
        included -- the stores sharing `vocab_path`."""
        parent = os.path.dirname(self.vocab_path)
        roots = {self.root_dir}
        if os.path.isdir(parent):
            for name in os.listdir(parent):
                if name.endswith(_CONTAINER_SUFFIX) and not name.startswith("."):
                    roots.add(os.path.join(parent, name))
        return sorted(roots)

    def _load_shared_vocab(self):
        if os.path.exists(self.vocab_path):
            with open(self.vocab_path, "r", encoding="utf-8") as f:
                return [
                    line.strip()
                    for line in f
                    if line.strip() and not line.startswith("#")
                ]
        # No shared file yet: build it once from the sibling sidecars.
        if self._sibling_vocab_checked:
            return []
        self._sibling_vocab_checked = True
        vocab = self._collect_sibling_vocab()
        if vocab:
            self._write_shared_vocab(vocab)
        return vocab

    def _collect_sibling_vocab(self):
        """Union of every sibling sidecar's vocabulary -- its ``#categories``
        header, or its in-use names if it has none -- in first-seen order,
        collapsing case/whitespace variants (see `normalized_category_key`)."""
        vocab, seen_keys = [], set()
        for root in self._sibling_roots():
            path = self._annotation_file_path(root)
            if not os.path.exists(path):
                continue
            sidecar = self._parse_sidecar(path)
            for name in sidecar["vocab"] or sorted(set(sidecar["tags"].values())):
                key = normalized_category_key(name)
                if key not in seen_keys:
                    vocab.append(name)
                    seen_keys.add(key)
        return vocab

    def _write_shared_vocab(self, vocab):
        with open(self.vocab_path, "w", encoding="utf-8") as f:
            f.writelines(f"{name}\n" for name in vocab)

    def _save_vocab(self):
        """Persist `_category_vocab` wherever this store keeps it."""
        if self.vocab_path is None:
            self.save()
        else:
            self._write_shared_vocab(self._category_vocab)

    @staticmethod
    def _is_categories_header(line):
        """True if line is a ``#categories`` header, canonical or
        hand-typed (``#categories``, ``#categories\t...``,
        ``#categories: ...``, ``#categories ...``) — but not some
        unrelated ``#categoriesX`` line."""
        prefix = "#categories"
        if not line.startswith(prefix):
            return False
        return len(line) == len(prefix) or not line[len(prefix)].isalnum()

    @staticmethod
    def _parse_categories_header(rest):
        """Parse the remainder of a ``#categories`` header line (after
        the ``#categories`` prefix) into a list of category names.

        Accepts the canonical tab-delimited form written by `save()` as
        well as a comma- or space-separated form, so a preset list can
        be hand-typed into a sibling file for a folder that hasn't been
        opened/annotated yet without needing literal tab characters."""
        rest = rest.lstrip(":").strip()
        if not rest:
            return []
        if "\t" in rest:
            delimiter = "\t"
        elif "," in rest:
            delimiter = ","
        else:
            delimiter = " "
        return [name.strip() for name in rest.split(delimiter) if name.strip()]

    @staticmethod
    def _parse_channel_colors(entries):
        """Parse ``["0=#ff8800:additive:1.0", ...]`` into
        ``{0: ("#ff8800", "additive", 1.0)}``, skipping malformed entries
        so a hand-edited or truncated file still loads."""
        result = {}
        for entry in entries:
            if not entry:
                continue
            try:
                idx_str, rest = entry.split("=", 1)
                color_hex, blend_mode, opacity_str = rest.split(":")
                result[int(idx_str)] = (color_hex, blend_mode, float(opacity_str))
            except (ValueError, IndexError):
                continue
        return result

    @staticmethod
    def _format_channel_colors(channel_colors):
        return "\t".join(
            f"{idx}={color_hex}:{blend_mode}:{opacity}"
            for idx, (color_hex, blend_mode, opacity) in sorted(
                channel_colors.items()
            )
        )

    def save(self):
        """Write the current header settings and categories out, data
        sorted by relative path. A store with a shared vocabulary file
        writes no ``#categories`` header (see `_save_vocab`)."""
        with open(self.file_path, "w", encoding="utf-8") as f:
            if self._category_vocab and self.vocab_path is None:
                f.write("#categories\t" + "\t".join(self._category_vocab) + "\n")
            if self.channel_colors:
                f.write(
                    "#channel_colors\t"
                    + self._format_channel_colors(self.channel_colors)
                    + "\n"
                )
            if self.channel_display:
                display = {index: state.to_saved() for index, state in self.channel_display.items()}
                f.write("#channel_display\t" + json.dumps(display, sort_keys=True) + "\n")
            if self.blackout:
                f.write("#blackout_outside_mask\t1\n")
            for relpath, category in sorted(self._categories.items()):
                confidence = self.confidences.get(relpath)
                if confidence is None:
                    f.write(f"{relpath}\t{category}\n")
                else:
                    f.write(f"{relpath}\t{category}\t{confidence:.4f}\n")

    # --- MutableMapping protocol: relpath -> category ---
    #
    # Gives editing/replacing entries plain dict idiom, plus the usual
    # Mapping extras (.get(), `in`, len(), .items(), ...) for free.

    def __getitem__(self, relpath):
        return self._categories[relpath]

    def __setitem__(self, relpath, category):
        """Tag relpath with category (empty/None clears the tag) and save."""
        self.load()
        self._apply(relpath, category)
        self.save()

    def __delitem__(self, relpath):
        self.load()
        del self._categories[relpath]
        self.confidences.pop(relpath, None)
        self.save()

    def __iter__(self):
        return iter(self._categories)

    def __len__(self):
        return len(self._categories)

    def update(self, other=(), **kwargs):
        """Batch-tag many relpaths at once, saving only once.

        Batch-annotating N tiles one `self[relpath] = category` at a time
        would rewrite the whole annotation file N times; this applies the
        same mutations but saves a single time at the end — the standard
        dict.update() contract, just persisted.
        """
        items = other.items() if hasattr(other, "items") else other
        self.load()
        for relpath, category in items:
            self._apply(relpath, category)
        for relpath, category in kwargs.items():
            self._apply(relpath, category)
        self.save()

    def _apply(self, relpath, category):
        """Set/clear relpath's category directly -- always drops any
        confidence, since this is the "a human is tagging this" path
        (see `update_with_confidence` for the AI-prediction path)."""
        if category:
            self._categories[relpath] = category
        else:
            self._categories.pop(relpath, None)
        self.confidences.pop(relpath, None)

    def get(self, relpath, default=None):
        """Return the category for relpath, or default if untagged."""
        return self._categories.get(relpath, default)

    def confidence(self, relpath):
        """AI confidence for relpath's current category, or None if it
        was set/confirmed by a human (see module docstring)."""
        return self.confidences.get(relpath)

    def tagged_items(self):
        """Every (relpath, category, confidence) currently tagged --
        confidence is None for a human-set/confirmed tag, a [0, 1] float
        for an unreviewed AI prediction (see module docstring). Mirrors
        `PooledAnnotations.tagged_items()` so callers like
        `AnnotationStatsPanel` can treat a single-folder store and a pool
        the same way."""
        return [
            (relpath, category, self.confidences.get(relpath))
            for relpath, category in self._categories.items()
        ]

    def update_with_confidence(self, items):
        """Batch-tag relpaths from an AI classifier: `(relpath, category,
        confidence)` triples, saving once. Unlike `update()`/
        `__setitem__`, this *keeps* the confidence -- it marks the tag as
        an unconfirmed prediction until a human overwrites it through the
        plain category-only API.

        Never replaces a human-set tag: callers pick untagged relpaths up
        front, but a human may have tagged one of them (in another window)
        while the classifier was running."""
        self.load()
        for relpath, category, confidence in items:
            if relpath in self._categories and relpath not in self.confidences:
                continue
            if category:
                self._categories[relpath] = category
                self.confidences[relpath] = confidence
            else:
                self._categories.pop(relpath, None)
                self.confidences.pop(relpath, None)
        self.save()

    def clear_unconfirmed(self):
        """Remove every tag that's still an unreviewed AI prediction
        (confidence is not None), leaving human-set/confirmed tags
        untouched. Saves once (no-op if nothing to remove). Returns the
        number of tags removed -- for a classifier to be able to
        re-predict a folder after a new training run without disturbing
        anything a human has already confirmed."""
        self.load()
        stale = list(self.confidences)
        for relpath in stale:
            self._categories.pop(relpath, None)
            self.confidences.pop(relpath, None)
        if stale:
            self.save()
        return len(stale)

    def remap(self, mapping):
        """Move tags to new relpaths in one save: `mapping` is old relpath
        -> new relpath, or -> None to drop that tag. Relpaths not in
        `mapping` keep their tags, unless a mapped tag lands on one -- a
        moved tag replaces whatever was there. Confidences move with their
        tags (an unreviewed prediction stays unreviewed). For re-keying a
        container's tags after its cells were re-exported under different
        cell_ids (see yeastprep's `core/tiles.py`)."""
        self.load()
        moved = {}
        for old, new in mapping.items():
            if old not in self._categories:
                continue
            category = self._categories.pop(old)
            confidence = self.confidences.pop(old, None)
            if new is not None:
                moved[new] = (category, confidence)
        for new, (category, confidence) in moved.items():
            self._categories[new] = category
            self.confidences.pop(new, None)
            if confidence is not None:
                self.confidences[new] = confidence
        self.save()

    def categories(self):
        """Predefined category vocabulary, if one has been set; otherwise
        the sorted list of distinct category names currently in use."""
        if self._category_vocab:
            return list(self._category_vocab)
        return sorted(set(self._categories.values()))

    def add_category(self, name):
        """Add name to the predefined vocabulary and persist.

        On first use (vocabulary still empty), seeds the vocabulary with
        whatever category names are already in use so existing tags don't
        silently drop out of the picker. No-ops if a case/whitespace variant
        of `name` is already present -- see `normalized_category_key`. This
        only ever appends to (or skips adding to) the `#categories` header
        line (or `categories.tsv`); it never touches existing per-tile tags.
        """
        name = name.strip()
        if not name:
            return
        self.load()
        if not self._category_vocab:
            self._category_vocab = self.categories()
        key = normalized_category_key(name)
        if any(normalized_category_key(existing) == key for existing in self._category_vocab):
            return
        self._category_vocab.append(name)
        self._save_vocab()

    def usage_count(self, name):
        """Number of tiles tagged with category `name` -- across every
        container sharing this store's vocabulary file, since that's what
        removing it from the vocabulary affects."""
        if self.vocab_path is None:
            return sum(1 for category in self._categories.values() if category == name)
        count = 0
        for root in self._sibling_roots():
            path = self._annotation_file_path(root)
            if os.path.exists(path):
                tags = self._parse_sidecar(path)["tags"]
                count += sum(1 for category in tags.values() if category == name)
        return count

    def remove_category(self, name):
        """Remove name from the predefined vocabulary and persist.

        Existing tags using this category are left untouched (still shown
        on their tiles) — only removed from the picker's choices.
        """
        self.load()
        if name in self._category_vocab:
            self._category_vocab.remove(name)
            self._save_vocab()

    def rename_category(self, old, new):
        """Rename a vocabulary entry and update any tiles tagged with it --
        in every container sharing this store's vocabulary file. Renaming
        onto a name already in the vocabulary merges the two."""
        new = new.strip()
        if not new or old == new:
            return
        self.load()
        if old in self._category_vocab:
            if new in self._category_vocab:
                self._category_vocab.remove(old)
            else:
                self._category_vocab[self._category_vocab.index(old)] = new
            self._save_vocab()
        if self.vocab_path is None:
            self._rename_tags(old, new)
            return
        for root in self._sibling_roots():
            store = self if root == self.root_dir else TileAnnotations(root)
            store._rename_tags(old, new)

    def _rename_tags(self, old, new):
        self.load()
        renamed = [relpath for relpath, category in self._categories.items() if category == old]
        for relpath in renamed:
            self._categories[relpath] = new
        if renamed:
            self.save()

    def set_channel_colors(self, channel_colors):
        """Persist the fast thumbnail grid's per-channel color/blend-mode
        /opacity overlay settings: ``{channel_idx: (color_hex, blend_mode,
        opacity)}``."""
        self.load()
        self.channel_colors = dict(channel_colors)
        self.save()

    def display_settings(self):
        from .channel_state import ChannelState

        states = {index: ChannelState(*colors) for index, colors in self.channel_colors.items()}
        states.update(self.channel_display)
        return states

    def set_display_settings(self, states):
        self.load()
        self.channel_display = dict(states)
        self.channel_colors = {index: state.colors for index, state in states.items()}
        self.save()

    def set_blackout(self, enabled):
        self.load()
        if self.blackout != enabled:
            self.blackout = enabled
            self.save()

    def relpath(self, abs_path):
        """Convert an absolute image path to this store's relpath key."""
        return os.path.relpath(os.path.abspath(abs_path), self.root_dir)
