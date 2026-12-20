# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Adaptive multi-column grid layout for label/switch pairs (e.g. 3 -> 2 -> 1)."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QRect, QSize, Qt, QTimer
from PySide6.QtWidgets import QLayout


class AdaptiveSwitchGridLayout(QLayout):
    """Lay out ``(label, control)`` pairs in the widest fitting column count.

    Candidates from ``column_counts`` (default ``(3, 2, 1)``) are tried from
    most columns to fewest. The layout selects the largest column count whose
    natural per-column label widths, label-to-control gaps, minimum control
    widths, and inter-column gaps all fit within the available width without
    clipping.

    Within each active column, every label takes that column's widest label's
    width so all controls in the column align vertically. When collapsed to
    one column, all labels share the widest label across all pairs.

    If ``two_column_reference`` is provided (a two-column
    ``ResponsiveFieldLayout``), two-column mode aligns column 1's start to the
    reference's second column whenever the reference itself is side by side
    and both switch columns fit without clipping; otherwise extra horizontal
    space is distributed evenly across columns.
    """

    def __init__(
        self,
        parent,
        pairs,
        *,
        spacing=24,
        column_spacing=24,
        row_spacing=12,
        column_counts=(3, 2, 1),
        two_column_reference=None,
    ):
        super().__init__(parent)
        counts = sorted({int(count) for count in column_counts if int(count) >= 1}, reverse=True)
        if 1 not in counts:
            counts.append(1)
        self.column_counts = tuple(counts)
        self.pairs = list(pairs)
        self.column_spacing = max(0, int(column_spacing))
        self.row_spacing = max(0, int(row_spacing))
        self.two_column_reference = two_column_reference
        self._items = []
        self._last_height = None
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(max(0, int(spacing)))
        if parent is not None:
            parent.installEventFilter(self)
        for label, control in self.pairs:
            self.addWidget(label)
            self.addWidget(control)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        return self._items[index] if 0 <= index < self.count() else None

    def takeAt(self, index):
        return self._items.pop(index) if 0 <= index < self.count() else None

    def invalidate(self):
        self._last_height = None
        super().invalidate()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.LayoutRequest:
            watched.updateGeometry()
        return super().eventFilter(watched, event)

    def expandingDirections(self):
        return Qt.Orientation.Horizontal

    def hasHeightForWidth(self):
        return True

    @staticmethod
    def _label_width(label):
        return max(label.minimumWidth(), label.sizeHint().width())

    @staticmethod
    def _minimum(widget):
        return widget.minimumSizeHint().expandedTo(widget.minimumSize()).boundedTo(
            widget.maximumSize()
        )

    def _active_indices(self):
        return [
            index
            for index in range(len(self.pairs))
            if not self._items[2 * index].isEmpty()
            and not self._items[2 * index + 1].isEmpty()
        ]

    def _candidate_counts(self, item_count):
        if item_count <= 1:
            return (1,)
        candidates = tuple(count for count in self.column_counts if count <= item_count)
        return candidates if 1 in candidates else (*candidates, 1)

    def _column_metrics(self, cols, active=None):
        """Return ``(label_widths, control_minima, column_minima)`` for ``cols``."""
        active = self._active_indices() if active is None else active
        if not active:
            return [], [], []
        cols = min(max(1, int(cols)), len(active))
        gap = self.spacing()
        label_widths = []
        control_minima = []
        column_minima = []
        for col in range(cols):
            col_indices = active[col::cols]
            label_w = max(self._label_width(self.pairs[i][0]) for i in col_indices)
            control_w = max(self._minimum(self.pairs[i][1]).width() for i in col_indices)
            label_widths.append(label_w)
            control_minima.append(control_w)
            column_minima.append(label_w + gap + control_w)
        return label_widths, control_minima, column_minima

    def column_label_widths(self, cols):
        """Per-column label widths when laid out across ``cols`` columns."""
        label_widths, _, _ = self._column_metrics(cols)
        return label_widths

    def column_minima(self, cols):
        """Minimum width required by each column when laid out across ``cols`` columns."""
        _, _, minima = self._column_metrics(cols)
        return minima

    def width_for_columns(self, cols):
        """Minimum total width (including margins) that fits ``cols`` columns."""
        left, _top, right, _bottom = self.getContentsMargins()
        active = self._active_indices()
        if not active:
            return left + right
        _, _, minima = self._column_metrics(cols, active)
        return left + right + sum(minima) + self.column_spacing * (len(minima) - 1)

    def column_count_for_width(self, width):
        """Return the largest candidate column count that fits inside ``width``."""
        active = self._active_indices()
        if not active:
            return 1
        for cols in self._candidate_counts(len(active)):
            if width >= self.width_for_columns(cols):
                return cols
        return 1

    def column_widths(self, width, cols=None):
        """Pixel widths of each column when laid out inside total ``width``."""
        left, _top, right, _bottom = self.getContentsMargins()
        active = self._active_indices()
        if not active:
            return []
        inner_width = max(0, int(width) - left - right)
        cols = self.column_count_for_width(width) if cols is None else min(max(1, int(cols)), len(active))
        _, _, minima = self._column_metrics(cols, active)
        if cols == 1:
            return [inner_width]

        reference = self.two_column_reference
        if cols == 2 and reference is not None and inner_width >= reference._wide_width():
            ref_widths = reference.column_widths(inner_width)
            if len(ref_widths) >= 2:
                first = ref_widths[0] + reference.column_spacing - self.column_spacing
                second = inner_width - self.column_spacing - first
                if first >= minima[0] and second >= minima[1]:
                    return [first, second]

        available = inner_width - self.column_spacing * (cols - 1)
        extra = max(0, available - sum(minima))
        widths = []
        remaining = extra
        for col_index, minimum in enumerate(minima):
            share = remaining // (cols - col_index)
            widths.append(minimum + share)
            remaining -= share
        return widths

    def minimumSize(self):
        left, top, right, bottom = self.getContentsMargins()
        active = self._active_indices()
        if not active:
            return QSize(left + right, top + bottom)
        min_width = self.width_for_columns(1)
        max_cols = self._candidate_counts(len(active))[0]
        min_height = self.heightForWidth(self.width_for_columns(max_cols))
        return QSize(min_width, min_height)

    def sizeHint(self):
        left, top, right, bottom = self.getContentsMargins()
        active = self._active_indices()
        if not active:
            return QSize(left + right, top + bottom)
        max_cols = self._candidate_counts(len(active))[0]
        width = self.width_for_columns(max_cols)
        return QSize(width, self.heightForWidth(width))

    def heightForWidth(self, width):
        return self._arrange(QRect(0, 0, max(1, int(width)), 0), apply=False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        height = self._arrange(rect, apply=True)
        parent = self.parentWidget()
        if parent is not None and self._last_height != height:
            self._last_height = height
            QTimer.singleShot(0, parent.updateGeometry)

    def _arrange(self, rect, *, apply):
        left, top, right, bottom = self.getContentsMargins()
        active = self._active_indices()
        parent = self.parentWidget()
        if not active:
            if apply and parent is not None:
                parent.setProperty("columnCount", 1)
                parent.setProperty("stacked", True)
            return top + bottom

        total_width = max(1, rect.width())
        cols = self.column_count_for_width(total_width)
        if apply and parent is not None:
            parent.setProperty("columnCount", cols)
            parent.setProperty("stacked", cols == 1)

        label_widths, _control_minima, _minima = self._column_metrics(cols, active)
        col_widths = self.column_widths(total_width, cols=cols)
        gap = self.spacing()

        col_xs = []
        cursor_x = rect.x() + left
        for col_width in col_widths:
            col_xs.append(cursor_x)
            cursor_x += col_width + self.column_spacing

        y = rect.y() + top
        row_count = (len(active) + cols - 1) // cols
        for row_index in range(row_count):
            row_indices = active[row_index * cols:(row_index + 1) * cols]
            row_entries = []
            row_height = 0
            for col_index, pair_index in enumerate(row_indices):
                label_item = self._items[2 * pair_index]
                control_item = self._items[2 * pair_index + 1]
                label_w = label_widths[col_index]
                col_w = col_widths[col_index]
                control_min_w = self._minimum(self.pairs[pair_index][1]).width()
                input_w = max(control_min_w, col_w - label_w - gap)
                label_h = label_item.sizeHint().height()
                control_h = (
                    control_item.heightForWidth(input_w)
                    if control_item.hasHeightForWidth()
                    else control_item.sizeHint().height()
                )
                row_height = max(row_height, label_h, control_h)
                row_entries.append((col_index, label_item, control_item, label_w, input_w, control_h))

            if apply:
                for col_index, label_item, control_item, label_w, input_w, control_h in row_entries:
                    x = col_xs[col_index]
                    label_item.setGeometry(QRect(x, y, label_w, row_height))
                    control_item.setGeometry(QRect(
                        x + label_w + gap,
                        y + (row_height - control_h) // 2,
                        input_w,
                        control_h,
                    ))

            y += row_height + self.row_spacing

        return (y - (rect.y() + top) - self.row_spacing) + top + bottom
