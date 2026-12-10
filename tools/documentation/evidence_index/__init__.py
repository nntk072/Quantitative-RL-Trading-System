"""Offline evidence index: machine-generated tables, figures and claim status from one manifest.

The package has three parts. ``model`` holds the typed records, label rules and
reference checks. ``build`` reads a manifest, hashes its sources, validates
findings against a frozen design and writes the bundle as bytes. ``cli`` exposes
``build`` and ``check`` (regenerate in memory and compare bytes).
"""
