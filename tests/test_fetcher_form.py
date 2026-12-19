# -*- coding: utf-8 -*-
"""Tests for the license fetcher's form filling, against a stand-in browser."""

import sys
from pathlib import Path

import pytest

# Offline Processing is gitignored; skip cleanly on a fresh clone.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Offline Processing'))
fetcher = pytest.importorskip(
    "DCA_License_Fetcher",
    reason="Offline Processing module not present (gitignored)",
)


class _Box:
    def __init__(self, page):
        self.page = page

    def get_attribute(self, name):
        return self.page.value

    def clear(self):
        self.page.value = ''

    def send_keys(self, text):
        self.page.value += text


class _Page:
    """A licenseNumber box that a late form re-render empties on given reads."""

    def __init__(self, blank_on_reads=()):
        self.value = ''
        self.reads = 0
        self.blank_on_reads = set(blank_on_reads)

    def find_element(self, by, ident):
        self.reads += 1
        if self.reads in self.blank_on_reads:
            self.value = ''
        return _Box(self)


def _fetcher_with(page):
    f = fetcher.DCALicenseFetcher.__new__(fetcher.DCALicenseFetcher)
    f.driver = page
    f.log = lambda *a, **k: None
    return f


def test_retypes_after_a_late_blank():
    # Typed on read 1, held on read 2, emptied by a re-render on read 3.
    page = _Page(blank_on_reads={3})
    assert _fetcher_with(page).fill_license_number(1930, timeout=2, settle=0.05, poll=0.01)
    assert page.value == '1930'
    assert page.reads > 3


def test_gives_up_when_the_box_never_holds():
    page = _Page(blank_on_reads=range(1, 100000))
    assert not _fetcher_with(page).fill_license_number(1930, timeout=0.2, settle=0.05, poll=0.01)
