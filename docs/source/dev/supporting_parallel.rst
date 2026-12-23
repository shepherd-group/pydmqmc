.. _dev-mpi:

Using MPI to Parallelize Methods
================================

In addition to :ref:`Numba<dev-numba>`, pydmqmc's :ref:`Methods<ref-methods>`
can be accelerated by adding optional support for mutliple CPU cores.
This is accomplished using the MPI standard and the `mpi4py <https://mpi4py.readthedocs.io/en/stable/mpi4py.html>`_ library.

MPI support must be be implemented on a per-Method basis, much like Numba support.
To facilitate this, pydmqmc offers the :class:`~pydmqmc.utils.ParallelHelper` class. 
This class contains many useful methods that will help you distribute the rows of a matrix among multiple cores.
It's advisable to use the :class:`~pydmqmc.utils.ParallelHelper` when possible to avoid direct usage of mpi4py,
as mpi4py is not very beginner-friendly.

If you're adding a new Method to pydmqmc, it's best to first
write the method for serial (single process) execution. Then, once you're sure your code is correct,
you can return to this guide to see how to use the :class:`~pydmqmc.utils.ParallelHelper`.

.. _mpi-concepts:

Conceptual Background
---------------------

The MPI standard allows a computational workload to be split among multiple CPU cores, referred to as "ranks."
You can think of these ranks as independent workers who mostly work on their own but occasionally come together
to share and collate individual results. The total number of ranks involved is referred to as the "size" of the MPI instance.

The pydmqmc :class:`~pydmqmc.utils.ParallelHelper` assumes each rank will "own" part of a larger matrix, as
diagramed below. In this example, a 4x4 matrix is split among two ranks (implying a size of 2). Like many things
in Python, these ranks are enumerated starting from zero.

.. figure:: /_static/domain_decomp.jpg
    :scale: 50
    :align: center
    :alt: Diagram of a 4x4 matrix being split among two MPI ranks. The first two rows go to rank 0 and the second two to rank 1.

    How the ParallelHelper utility would split a 4x4 matrix among two MPI ranks.

Ranks will all run the same source code. Their behavior may change based on ``if`` statements (such as ``if rank==0``) 
but otherwise all ranks will perform the same operations. The values of variables will differ among ranks, but each rank will
(unless otherwise specified) know the same variable names.

Since each rank acts independently, Rank 0 cannot access the part of the matrix owned by Rank 1 without explicitly asking for it.
Instead, each rank is expected to individually update their portion of the matrix.
Then, the designated "root" rank (conventionally Rank 0) will ask to collect the work of each individual rank, thereby reassembling
the (updated) matrix.

It's especially important to remember that each rank only owns *part* of a matrix it's operating on when performing calculations
that use other reference matrices, such as the Hamiltonian. When iterating over the decomposed matrix, the current index being
operated on will correspond to the same index in the reference matrix *plus some offset to the row index*. 
That is, a local index ``[i,j]`` becomes a global index of ``[(offset+i), j]``.
This is demonstrated in the diagram below.

.. figure:: /_static/indicies.jpg
    :scale: 50
    :align: center
    :alt: Diagram showing how the local index of a decomposed matrix (such as a density matrix) corresponds to the global index of a full-sized reference matrix (such as the Hamiltonian). 

Modifying Method Initialization
-------------------------------

Since running in parallel with multiple cores should be an optional feature, you need to modify your Method's initialization
function to take an optional ``parallel`` Boolean. We want parallel support to be optional because running with MPI adds extra
overhead that will only hamper our calculation if we aren't going to take advantage of it.

.. code-block:: python
    :emphasize-lines: 5, 7

    def __init__(
        self,
        system,
        rng_seed,
        parallel = False,
    ):
        super().__init__(system, parallel)  # self._parallel will default to False if not included here!

Then, within your ``__init__`` method you'll need to set up a :class:`~pydmqmc.utils.ParallelHelper`. Again, this
should only happen if the user wants to enable parallel support.

.. code-block:: python

    if self._parallel:
        self._ph = ParallelHelper(
                shape=(self.system.n_determinants, self.system.n_determinants)
            )

Note that a shape must be passed to the :class:`~pydmqmc.utils.ParallelHelper`. This is the shape of the matrix we want to
distribute and share the workload of updating; for example, for a DMQMC method this would be the density matrix.

Modifying Method Setup
----------------------

Since each rank is going to own part of whatever matrix you're splitting up, each rank should also only initialize
the rows it owns. Let's take a paired-down version of the generic :class:`~pydmqmc.methods.DensityMatrixQMC` ``setup()`` for example:

.. code-block:: python

    def setup(
        self,
        ...
        report_quants
    ):
        super().setup(report_quants)

        ...

        # Initialize the density matrix.
        # For parallel execution, this function will only return a limited number of rows.
        # We'll dig into this farther down.
        self._density_matrix = self._init_dm(...)

        # If we're running in parallel, the ParallelHelper can tell us 
        # how many rows each rank has. Otherwise, it's the total number of rows
        # for the whole density matrix (i.e., the number of determinants)
        nrows = self._ph.nrows if self._parallel else self.system.n_determinants

        # We then create a set of shifts that will be applied to the Hamiltonian.
        # We need the same number of rows as the density matrix (in whole or in part)
        # since the shift is based on the current state of the density matrix.
        # A given rank doesn't need to calculate shifts for rows of the density matrix we don't own!
        self._shift = np.zeros(nrows, dtype=np.float64)

Most of the fancy footwork will happen in the function called ``_init_dm()``, particularly if we need to randomly generate
our initial condition. It's best to entirely separate the serial (non-parallel) and parallel cases:

.. code-block:: python

    def _init_dm(
        self,
        init,
        ...
    ):

        if init == "random-uniform":
            if self._parallel:
                # Here we'll do initialization in parallel
            else:
                # Otherwise, we do what we did when we first wrote this Method

If we need a randomly-generated (or computationally intensive) initial matrix, it's best to do this
work on one single process. Then, these results can be copied to every other rank via a *broadcast*
and each rank can throw out all the rows it's not responsible for knowing:

.. code-block:: python

    def _init_dm(
        self,
        init,
        ...
    ):

        if init == "random-uniform":
            if self._parallel:
                if self._ph.is_root:
                    # Rank 0 does the heavy lifting
                    initial_matrix = ...
                else:
                    # Every other rank makes an empty matrix of the expected size.
                    # This is important because every rank needs to know that "initial_matrix"
                    # is a variable for the broadcast to work! Think of this as defining where
                    # each rank should save the data it receives from the root rank.
                    # It is also very important that we set the *type*!
                    initial_matrix = np.empty_=(..., dtype=np.float64)
                # Now, we share the contents of initial_matrix from root to every other rank
                initial_matrix = self._ph.broadcast(initial_matrix)
        
        if self._parallel:
            # With initial_matrix defined, all ranks need to throw out the rows they don't care about
            # (including the root rank). For this we use the `imin` and `imax` ParallelHelper attributes
            # which describe the start and end row indices for this rank.
            my_rows = initial_matrix[self._ph.imin : self._ph.imax]

        return my_rows

Modifying Method Updates
------------------------

There are two considerations we need to make when parallelizing our ``run()`` method: first, making sure each rank only tries to
access and update the rows it owns, and second, telling the ranks when they need to talk to each other to combine information.

Updating Only "Owned" Rows
++++++++++++++++++++++++++

Recall from :ref:`mpi-concepts` that we need to be careful about indices if we're using a full-sized matrix (such as the Hamiltonian)
to update one we've split among MPI ranks (such as the density matrix). Translating between a "local" index and a "global" index
requires adding some offset to the row. Take this example from :class:`~pydmqmc.methods.SymmetricBlochDMQMC` (that also uses :ref:`Numba<dev-numba>`):

.. code-block:: python
    :emphasize-lines: 7, 13, 17

    @staticmethod
    @njit
    def _integral_core(
        p: Array,
        H: Array,
        S: Array,
        row_offset: int,
    ):
        dets = p.shape[1]
        dp = np.zeros_like(p, dtype=np.float64)

        for i in range(p.shape[0]):
            global_i = row_offset + i
            for j in range(dets):
                # Diagonal update (death/cloning)
                Stot = H[0, 0] + S[i]
                dp[i, j] = p[i, j] / 2 * (Stot - H[global_i, global_i])
                dp[i, j] += p[i, j] / 2 * (Stot - H[j, j])

        return dp

Notice that we calculate and use the ``global_i`` row index for accessing the Hamiltonian ``H`` but use a local index ``i`` when accessing
the density matrix ``p`` and the shifts ``S``, since both of these are split across ranks. In order to do this, we need to pass in a ``row_offset``.
When running in serial, this offset is just zero. When in parallel, we can get the starting row index owned by each rank from the :class:`~pydmqmc.utils.ParallelHelper`:

.. code-block:: python

    if self._parallel:
            row_offset = self._ph.imin
    else:
            row_offset = 0

Synchronizing Information
+++++++++++++++++++++++++

Sometimes you'll need to tell the MPI ranks to talk to each other! One example is when we want to
report about our matrix of interest (such as the density matrix):

.. code-block:: python
    :emphasize-lines: 4, 6, 12

    def save_data(...):

        if self._parallel:
            self._prepare_report_matrix()

        if self.is_reporter:  # if we're running in parallel, are we Rank 0? If not parallel, is True.
            super().save_data(...)
            save_array(...)

    def _prepare_report_matrix(self):
        if self._parallel:
            self._report_matrix = self._ph.gather_rows(self._density_matrix)
        else:
            self._report_matrix = self._density_matrix

In this instance, we use the :meth:`~pydmqmc.utils.ParallelHelper.gather_rows` method to help reassemble all the "chunks"
owned by each rank into one big matrix.

Another example is adding up results from all ranks, such as finding the total number of ``psips`` in the entire density matrix.
Each rank finds the total ``psips`` for the rows it owns, and then we use :meth:`~pydmqmc.utils.ParallelHelper.allreduce_sum` to
add those results across all ranks. This is an example of a "reduction" operation; another common example is finding the minimum or maximum
across all ranks.

.. code-block:: python
    :emphasize-lines: 4

    # Find the number of psips in the whole density matrix
    npsip = np.sum(self._density_matrix)
    if self._parallel:
        npsip = self._ph.allreduce_sum(npsip)

See the documentation for :class:`~pydmqmc.utils.ParallelHelper` for more options!
