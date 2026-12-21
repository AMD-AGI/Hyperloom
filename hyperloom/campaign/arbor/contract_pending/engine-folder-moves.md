intent: Thirty-two engine modules move from `arbor/` into its subfolders; the contract names nine of them by path, and those paths change. Nothing a host runs, reads or writes changes.
author: named in the engine's own repository

## history

thirty-two of the engine's modules move from ``arbor/`` into its subfolders. The contract names a module by its path
where it says which code writes a record or reads a setting, and nine of the moved modules are named that way, at
ten places: the check's ``plan`` and ``makeup`` fields (``arbor/cli/plan.py``, ``arbor/lifecycle/makeup.py``), three
events' ``when`` (``arbor/launcher/worker.py``, ``arbor/records/inbox.py``, ``arbor/cli/repin.py``), the config's
``bar`` and ``skills_owed`` (``arbor/measure/noise.py``, ``arbor/lifecycle/owed.py``), and a session row's
``integration``, ``used`` and ``skills_owed`` (``arbor/launcher/integrate.py``, ``arbor/records/usage.py``,
``arbor/lifecycle/owed.py``). Each of those texts names the module's new path, and the sentence around it is as it
was. What moved, by the folder it is in now: ``cli`` (``caller``, ``check``, ``dry_run``, ``plan``, ``repin``,
``review``, ``status``), ``measure`` (``commands``, ``host_platform``, ``knobs``, ``noise``, ``rebaseline``),
``launcher`` (``dealer``, ``intake``, ``integrate``, ``rounds``, ``worker``), ``knowledge`` (``ledger``), ``policy``
(``prompts``), a new folder ``records`` (``account``, ``decisions``, ``inbox``, ``retraction``, ``row_metrics``,
``turn_metrics``, ``usage``), ``lifecycle``, which was a module and is a folder of the same name that gives every
name the module gave (``conflicts``, ``makeup``, ``owed``), and ``directions`` (``mapgen``, ``revisit``,
``subfloor``). A moved module is imported under its folder's name (``arbor.check`` is ``arbor.cli.check``); nothing
is left under the old name. Nothing a host runs, reads or writes changes: every command is ``python3 -m arbor
<command>`` as before, with the same flags, payloads, exit codes, records and file names in a session; ``python3 -m
arbor.directions`` is as it was; the files a host knows a checkout by (``arbor/component.py``,
``arbor/__main__.py``, ``docs/hosts.md``) and the ones a host reads as text (``arbor/component.py``,
``arbor/objective.py``, ``arbor/version.py``, ``arbor/secret_env.py``) are where they were; and ``arbor.host``,
``arbor.interface``, ``arbor.component``, ``arbor.objective``, ``arbor.base_launch``, ``arbor.chapters``,
``arbor.frameworks``, ``arbor.plugins`` and ``arbor.policy.claude_loop`` keep their names. A numbered version's
paragraph above names a module where it was at that version. The reason is the host's coding standard, which lets a
folder hold fifty entries at most (a source file, or a subfolder that holds one): ``arbor/`` held seventy-seven.

## guide

Nothing to do for a host that starts Arbor's commands and reads its records: no command, flag, payload, exit code or
record changes, and the files a host knows a checkout by or reads as text are where they were. A host that imports
one of the moved modules from a checkout imports it under its new name (the version's paragraph in `python3 -m arbor
interface` lists each module with its folder); `arbor.host`, `arbor.interface`, `arbor.component`,
`arbor.objective`, `arbor.base_launch`, `arbor.chapters`, `arbor.frameworks`, `arbor.plugins` and
`arbor.policy.claude_loop` keep their names. `python3 -m arbor interface --json` names nine modules by their new
paths, in texts that say which code writes a record; no key or value a host compares changes.
