intent: Record the host's amdgpu driver version and its bound card count at every start, so an A/B can tell a driver that moved under it from a change in the code.
author: named in the engine's own repository

## history

``platform.json`` says how the host was tuned, so that a de-tuned machine is not read as a code regression. It did
not say which ``amdgpu`` driver that host ran. The stack inside a container is pinned by the image id the scope
records, but the driver is the host's, outside any image: a node rebooted onto a new one between the arms of an
A/B moves the number with nothing on the record to say so, and the delta is attributed to the code. A run on the
host names no image at all, and there nothing named the driver. Two fields are added to the record, read from two
files the probe had not read before; it opens no device and spawns nothing, so it stays safe in a SIGTERM handler.
``amdgpu_driver`` is the loaded module's version, ``"unknown"`` both where no module is loaded and where one is
whose ``version`` file is absent, which ``kernel`` names instead. ``amdgpu_host_count``
is the PCI devices bound to it, null where none are readable; it is the HOST's cards and says so in its name,
because the campaign's are under ``gpu`` and a count read as the lease's would be wrong on a shared node. Nothing
is refused on either, as nothing is refused on the host half: a campaign on an older driver is still measuring
something, and the record is what makes the question answerable a week later.

## guide

Two new keys on ``platform.json``: ``amdgpu_driver``, a string that is ``"unknown"`` where the module is not
loaded or carries no version file, and ``amdgpu_host_count``, an integer, or null where no card is bound
or the driver's directory cannot be listed. A reader that wants to compare two starts should treat a
difference in ``amdgpu_driver`` the way it treats a difference in ``kernel``: the two readings are not of the same
machine state. Nothing else changes, and a record written before this version simply lacks the keys.
