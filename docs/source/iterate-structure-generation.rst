######################
 Structure Generation
######################

The ``iterate`` command builds molecular libraries by attaching substituents to selected sites on one or more skeleton
molecules. It enumerates the requested substitution patterns, optimizes each attached structure with RDKit ETKDGv3 or
Joint Lagrange Geometry Optimization (JLGO), and writes the successful structures as XYZ files.

For the complete command-line option reference, see :doc:`Iterate CLI Options <iterate-cli-options>`.

*************
 Quick Start
*************

Generate an annotated YAML template, edit its molecule paths and attachment sites, and then run it:

.. code:: bash

   # Generate iterate_template.yaml
   chemsmart run iterate yaml -g

   # Generate structures with the default ETKDG algorithm
   chemsmart run iterate yaml -f iterate_template.yaml -o results

   # Write one XYZ file per structure, using four worker processes
   chemsmart run --num-cores 4 iterate yaml -f iterate_template.yaml \
       --separate-outputs -d ./library

The command has an input-format layer (currently ``yaml`` or ``direct``) and an optional algorithm subcommand (``etkdg``
or ``jlgo``):

.. code:: text

   chemsmart run iterate yaml -f CONFIG.yaml [YAML_OPTIONS] \
       [ALGORITHM [ALGORITHM_OPTIONS]]

   chemsmart run iterate direct [DIRECT_INPUT_OPTIONS] [INPUT_OPTIONS] \
       [ALGORITHM [ALGORITHM_OPTIONS]]

If the algorithm subcommand is omitted, YAML input uses the algorithm in the YAML ``algorithm`` block. If neither is
provided, ETKDG is used. Direct input has no YAML algorithm block, so it uses ETKDG unless an algorithm subcommand is
provided.

********************
 Configuration File
********************

All atom indices refer to the original input molecule and are 1-based. Relative paths are resolved against the YAML
file directory. A skeleton has one ``link_indices`` entry per physical atom; each entry can belong to several groups.

.. code:: yaml

   skeletons:
     - file_path: ./phosphine.sdf
       label: P
       skeleton_indices: [1]
       bond_order_overrides: []
       link_indices:
         - index: 1
           groups: [1, 2]
           target_bond_order_sum: 3
           max_attachments: 2
           preferred_remove_branch_starts: [2, 3, 4]
   substituents:
     - file_path: ./methane.sdf
       label: Me
       link_index: 1
       groups: [1]
       attachment_bond_order: 1
     - file_path: ./water.sdf
       label: OH
       link_index: 1
       groups: [2]
       attachment_bond_order: 1
   algorithm:
     name: etkdg
     options:
       random_seed: 42
       num_conformers: 2

Verify these example indices against your actual files. Run with ``-cm global`` to allow Me/OH mixtures on P; the
independent default generates the two groups separately and takes their union.

Defaults and Bond Budgets
============================

``target_bond_order_sum`` is the sum of adjacent bond orders, not oxidation state or neighbor count. Its default is
RDKit's default valence for the element, not the maximum valence inferred from the input. Pentavalent P therefore needs
an explicit target of ``5``. Targets support nonnegative half-integers through ``12``. Internal bonds and overrides
support ``1``, ``1.5``, ``2``, and ``3``. Attachment orders support only ``1``, ``2``, and ``3`` (default ``1``).

For every link used in the current combination, after applying internal overrides:

.. code:: text

   required removal = initial bond-order sum + sum(attachment orders) - target
   initial - actually removed + actually added = target

An unused link is not cleaned and is not forced to meet a new target. A zero requirement does not cause automatic
deletion, but mandatory deletions still apply and can make the combination infeasible. A negative requirement cannot
be fixed by deletion. No hydrogen is added, and removal is never truncated or rounded to an approximate match.

``max_attachments`` defaults to ``1`` and counts incoming substituents, not branches to remove. Substituents plan their
own cleanup once using their declared attachment order and RDKit default capacity; there is no substituent target
field. Existing vacancies count toward the capacity needed for double/triple attachments.

Branch Selection and Protection
===============================

``remove_branch_starts`` lists mandatory deletions; any remaining required capacity is selected automatically.
``preferred_remove_branch_starts`` lists candidates to try first without requiring them all to be deleted. Both default
to empty and cannot both be nonempty. Within each candidate tier, selection orders branches by atom count, the atomic
number of the actual directly bonded starting atom, then its original index. Thus equal-sized H/F branches prefer H
regardless of atom numbering. Ordered backtracking finds an exact sum, rather than greedily accepting the first branch.

Each branch is the start-side component after cutting the link--start bond. Manual starts must be valid, distinct,
and directly bonded. Rings that remain connected after the cut, protected ``skeleton_indices``, other configured link
atoms, overlapping deletions, and duplicate manual starts are rejected. Automatic candidates exclude illegal branches.
Double and triple bonds can be cut when the remaining protections and budget permit it. All site plans are checked
together before a worker executes them; workers do not choose new branches.

``skip_cleanup`` defaults to ``false``. It preserves all atoms and conflicts with nonempty removal lists. For a skeleton
link it supplies one attachment opportunity, conflicts with an explicitly supplied ``max_attachments``, and still
requires the final target equality. For a substituent it bypasses internal cleanup and its implicit valence check;
use prepared inputs for special capacities that the default cannot describe. It does not guarantee that an embedding
algorithm or force field will accept the resulting chemistry.

Explicit Graphs and Overrides
================================

Each molecule entry may contain, for example:

.. code:: yaml

   bond_order_overrides:
     - atoms: [1, 2]
       order: 1

Overrides modify existing internal edges only. Missing edges, self-bonds, invalid numbers, and duplicate undirected
pairs are errors. SDF input retains its explicit atom/bond table; coordinate-only input is inferred once. Corrected
bonds are retained through planning, deletion remapping, worker dispatch, and assembly. ETKDG builds the declared
single/double/triple connection directly and never downgrades an unsupported aromatic bond to single. An unrepresentable
aromatic graph is an algorithm failure with a reason.

JLGO keeps each fragment rigid and uses the same explicit assembly graph. Its attachment distance estimate is the
covalent-radius sum for a single bond, multiplied by ``0.90`` for a double bond or ``0.85`` for a triple bond. Each
attachment has its own distance constraint, including multiple attachments to one skeleton atom. These are geometric
estimates, not element-specific chemical validity rules.

XYZ output stores coordinates and elements only. Reopening it cannot restore declared bond orders. The plain-text
report retains original/corrected input bonds, executed deletion plans, index mappings, attachment counts, and the final
explicit bond table in output atom order. Use these tables when checking overrides and multiple bonds.

***********************************
 Attachment Groups and Expansion
***********************************

Distinct group numbers form a global contiguous sequence starting at ``1``; a group may occur at several indices.
For each active atom, Iterate enumerates zero through ``max_attachments`` attachments with replacement. AA, AB, and BB
are distinct multisets; BA is not a separate combination. Different actual deletion sets remain distinct.
Only one deterministic exact cleanup solution is selected per atom and attachment sum, with cached feasibility results.
The all-empty combination is excluded.

``independent`` runs each group separately, then deduplicates their union. It does not mix groups on a shared atom.
``global`` pools the allowed candidates from all of an atom's groups before enumeration. ``--max-substituted-sites``
counts actual attachments across the entire combination: two attachments on one P count as two. Omitted or ``0`` means
unlimited. Display-label collisions are resolved using a stable identity suffix.

Configuration errors are distinct from ordinary bond-budget rejections. Infeasible selections are reported and filtered
before worker dispatch. If no feasible nonempty combinations remain, the run returns ``ITR-PLAN-001`` with a readable
explanation. Embedding/optimization failures have their own execution-stage details.

Python Interfaces
=================

Python task callers validate new-model input with ``validate_iterate_config`` and place the returned ``skeletons`` and
``substituents`` in ``IterateJobSettings``. YAML and direct commands perform this normalization at their input boundary.
The runner consumes the normalized configuration and plans cleanup before worker dispatch.

Cleanup uses ``MolecularFragment``, ``CleanupPlanner``, ``CleanupPlan`` and ``execute_cleanup``.
Plans receive the actual
sum of attachment bond orders; execution returns the cleaned fragment and its original-to-current atom mapping.
Both algorithm builders accept a ``MolecularFragment`` and a ``list[Attachment]``. Each attachment explicitly supplies
its fragment, mapped 1-based skeleton/substituent link indices and bond order. The algorithms validate these objects
and use their retained graphs.

*********************
 Algorithm Selection
*********************

ETKDG (default)
===============

The ``etkdg`` algorithm uses RDKit ETKDGv3 distance-geometry embedding. In the default local mode, the processed
skeleton atoms are fixed while the attached substituent atoms are embedded. Global mode re-embeds the complete combined
molecule. ETKDG is used when neither the YAML file nor the CLI selects an algorithm explicitly.

Algorithm options can be declared in YAML:

.. code:: yaml

   algorithm:
     name: etkdg
     options:
       use_global_optimization: false
       num_conformers: 10
       random_seed: 42

They can also be supplied through an algorithm subcommand:

.. code:: bash

   chemsmart run iterate yaml -f config.yaml etkdg \
       --num-conformers 10 --random-seed 42

Explicit CLI algorithm options take precedence over YAML options. See :doc:`Iterate CLI Options <iterate-cli-options>`
for all names, defaults and validation rules.

JLGO
====

Joint Lagrange Geometry Optimization (``jlgo``) places all substituents in a combination through a joint 6K-dimensional
optimization, where K is the number of attached substituents. It keeps each linking atom on its bond sphere while
minimizing steric clashes. Single- and multi-substituent structures use the same joint optimization path.

Because ETKDG is the built-in default, select JLGO explicitly on the CLI:

.. code:: bash

   chemsmart run iterate yaml -f config.yaml jlgo

JLGO can also be selected in the YAML file:

.. code:: yaml

   algorithm:
     name: jlgo
     options:
       use_adaptive_sampling: true
       max_starts: 8

*************************
 Execution and Debugging
*************************

The top-level ``-n/--num-cores`` option sets both the available core count and the maximum number of Iterate worker
processes. When omitted, the selected server's configured core count is used. ``-t/--timeout`` sets the timeout in
seconds for each combination, not for the entire run.

Like other CHEMSMART Jobs, Iterate runs through the generic ``Job.run()`` pathway. Detailed progress and final
combination statistics are written to the run report rather than presented by an Iterate-specific terminal progress
interface.

For development diagnostics, enable the existing top-level debug flag:

.. code:: bash

   chemsmart run --debug iterate yaml -f config.yaml

Debug mode exposes detailed Iterate worker logs and RDKit warnings. Failure details are recorded in the run report in
normal mode.

********************
 Outputs and Report
********************

Structure output
================

By default, successful structures are written to one multi-structure XYZ file named
``<configuration_stem>_iterate.xyz``. The name can be overridden with ``-o/--outputfile``. Each structure's XYZ comment
line contains its combination label, for example ``benzene_1Me_3OH``.

With ``--separate-outputs``, each successful combination is written as ``<combination_label>.xyz`` in the directory
selected by ``-d/--directory``. Existing files with the same names may be overwritten.

The generated atom ordering consists of the processed skeleton followed by the attached substituent blocks. XYZ stores
elements, coordinates and the combination label; it does not encode molecular charge or multiplicity.

If all combinations fail, ``iterate`` does not create an empty merged XYZ file. In a partially successful completed run,
successful structures are kept and the report records an error termination.

Run report
==========

After YAML parsing and validation succeeds and the runner starts, ``iterate`` attempts to write a Gaussian-log-style
plain-text report named ``<config_stem>_iterate.out``. For example, ``123.yaml`` produces ``123_iterate.out``. The
report is placed beside the merged XYZ, in the separate-output directory, or in the current directory when no output
directory is specified.

The report records the input entries, resolved algorithm options, combination counts, per-combination results,
input/execution/timeout/write failures, output paths and final statistics. It ends with one of:

.. code:: text

   Normal termination of CHEMSMART Iterate at <time>.
   Error termination of CHEMSMART Iterate at <time>.

Configuration and usage errors (exit code 2) occur before the runner starts and do not produce a run report. Reports for
an unexpected internal error or SIGINT are best effort, and report writing can itself fail.

*******************************
 Report Status and Error Codes
*******************************

A run terminates normally only when every requested combination and output write succeeds. A partially successful run is
an error termination, but its successfully delivered structures are retained.

The report records an internal status of ``0`` for normal termination, ``1`` for runtime error termination, or ``130``
for an interrupted run. The production CLI returns a nonzero exit status on a failed Iterate run.
CLI usage or YAML configuration errors fail before molecule generation with Click exit code ``2`` and
do not create an Iterate run report.

The report can list several error codes when several failure types occur:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   -  -  Error code
      -  Meaning
   -  -  ``ITR-PLAN-001``
      -  No feasible nonempty combinations; inspect bond-budget rejections.
   -  -  ``ITR-INPUT-001``
      -  Input molecule load error before combination execution.
   -  -  ``ITR-EXEC-001``
      -  Combination preprocessing or algorithm execution failure.
   -  -  ``ITR-TIMEOUT-001``
      -  Combination execution timeout.
   -  -  ``ITR-WRITE-001``
      -  Structure output write failure.
   -  -  ``ITR-INTERNAL-001``
      -  Unexpected internal error.
   -  -  ``ITR-INTERRUPTED-001``
      -  Run interrupted by the user.

**********
 Examples
**********

.. code:: bash

   # Merged output with the default ETKDG algorithm
   chemsmart run iterate yaml -f config.yaml -o results

   # Cross-combine explicit groups and write one file per structure
   chemsmart run --num-cores 4 iterate yaml -f config.yaml -cm global \
       --separate-outputs -d ./library

   # ETKDG local embedding with a fixed random seed
   chemsmart run iterate yaml -f config.yaml etkdg --random-seed 42

   # ETKDG global embedding
   chemsmart run iterate yaml -f config.yaml etkdg --global

   # Select JLGO instead of the default ETKDG algorithm
   chemsmart run iterate yaml -f config.yaml jlgo

For all common and algorithm-specific options, see :doc:`Iterate CLI Options <iterate-cli-options>`.
