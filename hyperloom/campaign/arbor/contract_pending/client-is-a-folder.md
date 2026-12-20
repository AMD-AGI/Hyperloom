intent: The reference client is a folder, `arbor/host/`, where it was one file: a host that copied the file copies the folder.
author: named in the engine's own repository

## history

the reference client is a folder. The client (``arbor.host``) was one file, ``arbor/host.py``, and the contract
said so: its ``client`` named that file and promised that one file copied alone works the same. It is a package
now, ``arbor/host/``: an entry that gives every name the module had, and three parts beside it (the contract's
names as the client reads them, the messages, and what a host reads of a session). ``client.file`` is
``arbor/host/``, and ``client.needs`` says: the Python standard library alone; importing it loads nothing of
Arbor's outside its own folder, and that folder copied alone works the same. Nothing else of the client changes:
``import arbor.host`` and every name it gave (``check``, ``launch``, ``Run``, ``send``, ``end``, ``keeps``, the
names of the record files) are as they were, and so is what each does. What a host that keeps its own copy of the
client copies now is the folder, four files: ``__init__.py``, ``names.py``, ``messages.py`` and ``records.py``.
The client imports the standard library and its own parts alone, the parts by imports relative to the folder, so
the folder works under whatever name a tree gives it, with nothing else of Arbor's beside it. A copy of the one
file that a host took at an earlier version keeps working against an Arbor with this change, as it did: it finds
Arbor's package in the checkout it is given by the same two files (``__main__.py`` and ``interface.py``), starts
the same commands and reads the same records, and it speaks the version it was copied at; nothing of Arbor reads
a host's copy. So no host has to act at this version: the folder is what is copied the next time a host takes a
newer client. The reason is the host's coding standard, which lets a module be 1,200 lines at most: the client
was 1,463.

## guide

Nothing to do for a host that imports `arbor.host` from a checkout, or that starts Arbor's commands itself. For
a host that keeps a copy of the client in its own tree: the copy of the one file `arbor/host.py` it has keeps
working against a newer Arbor as it did, at the version it was copied at. To take a newer client, copy the
folder `arbor/host/` in place of the one file (four files: `__init__.py`, `names.py`, `messages.py`,
`records.py`), under any name, with nothing else of Arbor's, and pass `arbor=<the checkout>` as before.
`client.file` in `python3 -m arbor interface --json` names a folder now.
