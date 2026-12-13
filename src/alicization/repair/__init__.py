"""Repair of a misheard word the user corrects by spelling it out (controller.repair; internal architecture).

* ``hint``     - deterministic parse of the correction (「杉树的杉」「不是 A，是 B」「W の C」「A じゃなくて B」 ...) and its
                 resolution against the pending request by reading; runs in the earfix worker (envs/earfix: the
                 reading libraries), op ``repair``.
* ``detect``   - is this turn a correction? patterns first, an optional parallel single-token judge after.
* ``pending``  - the user's last request that led to a lookup / tool call / no answer, kept outside the history window.
* ``redo``     - the system's re-issued turn (「用户把『X』改成了『Y』…」), and the check against a copied reply opening.
* ``gate``     - the controller side: hold the brain's first output until the verdict, then redo or let it through.
"""
