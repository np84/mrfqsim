#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION

#include <iostream>

#include <omp.h>

#if defined(_MSC_VER) && defined(_DEBUG)
#undef _DEBUG
#include <Python.h>
#define _DEBUG 1
#else
#include <Python.h>
#endif

#include <numpy/arrayobject.h>
#include <numpy/random/bitgen.h>
#include <numpy/random/distributions.h>

#define _USE_MATH_DEFINES
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <new>
#include <string>

#define numeric_t double
#define npy_t NPY_DOUBLE

#include <NATIVE/GRAPH>
#include <NATIVE/OPT>
#include <NATIVE/BP>
#include <NATIVE/INF>
#include <NATIVE/VE>
#include <NATIVE/MRF>
#include <NATIVE/SQM>

#include <utility>

#include <fenv.h>

#include "constants.hpp"


namespace NATIVE {

	template <class idx_t, class val_t>
	class Model {
		private:
			NATIVE::AbstractGraph<idx_t>* G = NULL;
			NATIVE::AbstractMRF<idx_t,val_t>* P = NULL;
			NATIVE::InferenceAlgorithm<idx_t,val_t>* I = NULL;

			PyArrayObject* x_ref = NULL;
			PyArrayObject* y_ref = NULL;
			PyArrayObject* e_ref = NULL;

			std::string inf_name;

			idx_t* clamped = NULL;

		public:

			Model(NATIVE::AbstractGraph<idx_t>* _G, NATIVE::AbstractMRF<idx_t,val_t>* _P, NATIVE::InferenceAlgorithm<idx_t,val_t>* _I) {
				G = _G;
				P = _P;
				I = _I;
			}

			~Model() {
				if ( I )
					delete I;
				if ( G )
					delete G;
				if ( P )
					delete P;

				if ( x_ref )
					Py_DECREF(x_ref);
				if ( y_ref )
					Py_DECREF(y_ref);
				if ( e_ref )
					Py_DECREF(e_ref);

				if ( clamped )
					delete[] clamped;
			}

			NATIVE::AbstractGraph<idx_t>* graph() {
				return G;
			}

			NATIVE::AbstractMRF<idx_t,val_t>* mrf() {
				return P;
			}

			NATIVE::InferenceAlgorithm<idx_t,val_t>* engine() {
				return I;
			}

			void set_engine(NATIVE::InferenceAlgorithm<idx_t,val_t>* _I, const std::string& name = std::string()) {
				I = _I;
				P->set_engine(_I);
				inf_name = name;
			}

			void set_engine_name(const std::string& name) {
				inf_name = name;
			}

			const char* engine_name() {
				return inf_name.empty() ? NULL : inf_name.c_str();
			}

			void set_stats(PyArrayObject*& _e) {
				if ( _e != e_ref) {
					if ( e_ref )
						Py_DECREF(e_ref);
					if ( _e )
						Py_INCREF(_e);
					e_ref = _e;
				}
			}

			void set_weights(PyArrayObject*& _x) {
				if ( _x != x_ref) {
					if ( x_ref )
						Py_DECREF(x_ref);
					if ( _x )
						Py_INCREF(_x);
					x_ref = _x;
				}
			}

			void set_nstates(PyArrayObject*& _y) {
				if ( _y != y_ref) {
					if ( y_ref )
						Py_DECREF(y_ref);
					if ( _y )
						Py_INCREF(_y);
					y_ref = _y;
				}
			}

			void set_clamp_map(idx_t * m) {
				clamped = m;
			}

			idx_t* clamp_map() {
				return clamped;
			}

			PyObject* weights() {
				return (PyObject*)x_ref;
			}

			PyObject* nstates() {
				return (PyObject*)y_ref;
			}

			PyObject* stats() {
				return (PyObject*)e_ref;
			}
	};
}

	bitgen_t* g_bitgen = NULL;
	// Owns the numpy Generator backing the global engine g_bitgen; retained for the
	// module's lifetime so g_bitgen never dangles. Re-seeding via qugm_seed appends
	// the previous Generator to a keepalive list: engines constructed earlier
	// hold the old bitgen pointer, so it must outlive them.
	static PyObject* g_default_rng = NULL;
	static std::vector<PyObject*> g_rng_keepalive;

	inline PyObject* py_none() {
		return Py_NewRef(Py_None);
	}

	inline PyObject* getNamed(const char* ckey, PyObject *args, PyObject *kwargs, const size_t idx = -1, PyObject* def = 0);

	// Rebuild the module RNG from a seeded numpy Generator and set the global
	// seeding state used by engines that spawn their own streams.
	PyObject *qugm_seed(PyObject *self, PyObject *args, PyObject *kwargs) {
		PyObject* seed_obj = getNamed(c_seed, args, kwargs, 0);
		if (seed_obj == NULL || !PyLong_Check(seed_obj)) {
			PyErr_SetString(PyExc_TypeError, "seed must be a non-negative integer");
			return NULL;
		}
		const long long seed = PyLong_AsLongLong(seed_obj);
		if (PyErr_Occurred())
			return NULL;
		if (seed < 0) {
			PyErr_SetString(PyExc_ValueError, "seed must be a non-negative integer");
			return NULL;
		}

		PyObject *nprand = PyImport_ImportModule("numpy.random");
		if (nprand == NULL)
			return NULL;
		PyObject *def_rng = PyObject_GetAttrString(nprand, "default_rng");
		Py_DECREF(nprand);
		if (def_rng == NULL)
			return NULL;
		PyObject *rng = PyObject_CallFunction(def_rng, "L", seed);
		Py_DECREF(def_rng);
		if (rng == NULL)
			return NULL;
		PyObject *bit_generator = PyObject_GetAttrString(rng, "bit_generator");
		if (bit_generator == NULL) {
			Py_DECREF(rng);
			return NULL;
		}
		PyObject *capsule = PyObject_GetAttrString(bit_generator, "capsule");
		Py_DECREF(bit_generator);
		if (capsule == NULL) {
			Py_DECREF(rng);
			return NULL;
		}
		bitgen_t* newB = (bitgen_t*) PyCapsule_GetPointer(capsule, "BitGenerator");
		Py_DECREF(capsule);
		if (newB == NULL) {
			Py_DECREF(rng);
			return NULL;
		}

		if (g_default_rng != NULL)
			g_rng_keepalive.push_back(g_default_rng);
		g_default_rng = rng; // retained for the module's lifetime
		g_bitgen = newB;

		NATIVE::g_seed = seed;
		NATIVE::g_seed_stream = 0;

		return py_none();
	}

	inline PyArrayObject* new_array_or_null(const int nd, const npy_intp* dims, const int typenum) {
		PyArrayObject* arr = (PyArrayObject*) PyArray_SimpleNew(nd, dims, typenum);
		if (arr == NULL && !PyErr_Occurred())
			PyErr_NoMemory();
		return arr;
	}

	inline std::string require_utf8(PyObject* obj, const char* name) {
		if (obj == NULL) {
			PyErr_Format(PyExc_TypeError, "%s must be provided", name);
			return std::string();
		}
		if (!PyUnicode_Check(obj)) {
			PyErr_Format(PyExc_TypeError, "%s must be a string", name);
			return std::string();
		}
		const char* value = PyUnicode_AsUTF8(obj);
		if (value == NULL)
			return std::string();
		return std::string(value);
	}

	inline PyObject* getNamed(const char* ckey, PyObject *args, PyObject *kwargs, const size_t idx, PyObject* def);

	// Fetch a string argument (positional idx or kwarg ckey), defaulting to
	// `def`. Frees the temporary default on every path -- callers used to
	// create the PyUnicode default by hand and leak it on early error
	// returns. Sets a Python exception and returns "" on a non-string value.
	inline std::string getNamedString(const char* ckey, PyObject *args, PyObject *kwargs, const size_t idx, const char* def) {
		PyObject* d = def ? PyUnicode_FromString(def) : NULL;
		std::string out = require_utf8(getNamed(ckey, args, kwargs, idx, d), ckey);
		Py_XDECREF(d);
		return out;
	}

	template <class T>
	inline T* allocate_array(const size_t count) {
		T* ptr = new (std::nothrow) T[count];
		if (ptr == NULL)
			PyErr_NoMemory();
		return ptr;
	}

	template <class T>
	inline T* allocate_zeroed_array(const size_t count) {
		T* ptr = allocate_array<T>(count);
		if (ptr != NULL)
			std::memset(ptr, 0, sizeof(T) * count);
		return ptr;
	}

	inline PyObject* getNamed(const char* ckey, PyObject *args, PyObject *kwargs, const size_t idx, PyObject* def) {
		const size_t len = PyTuple_GET_SIZE(args);
		size_t klen = 0;
		if ( kwargs )
			klen = PyDict_Size(kwargs);

		PyObject* res = NULL;

		if ( idx < len ) {
			res = PyTuple_GET_ITEM(args, idx);
			return res;
		}

		if ( klen ) {
			res = PyDict_GetItemString(kwargs, ckey);
		}

		if ( !res && def ) {
			return def;
		}

		return res;
	}

	template <int T, class C>
	inline PyArrayObject* extractObserved(PyObject *args, PyObject *kwargs, const long n, const size_t* Y, size_t N = 1) {

		PyArrayObject* res = NULL;

		if (kwargs)
			for ( long i=0; i<n; ++i ) {
				std::string X_str = std::string("X") + std::to_string(i);
				const char* ckey = X_str.c_str();
				PyObject* val = PyDict_GetItemString(kwargs, ckey);

				if ( val != NULL ) {
					if ( res == NULL ) {
						const npy_intp _t[2] = {(long) N, (long) n};
						res = new_array_or_null(2, _t, T);
						if (res == NULL)
							return NULL;
						C *X = (C*)PyArray_DATA(res);
						for ( long j=0; j<N*n; ++j ) {
							X[j] = (C)-1;
						}
					}
					
					C *X = (C*)PyArray_DATA(res);
					const long dx = PyLong_AsLong(val);
					if (PyErr_Occurred()) {
						Py_DECREF(res);
						return NULL;
					}
					
					if ( dx >= 0 && (size_t) dx < Y[i] )
						for ( long j=0; j<N; ++j )
							X[j*n+i] = (C) dx;
				}
			}

		return res;
	}

	NATIVE::AbstractGraph<size_t> *construct_graph(PyObject *_arr, std::string type = "None", const size_t n = 0, size_t target = 0){
		if ( type == "clique" ){
			if (_arr == NULL) {
				PyErr_SetString(PyExc_TypeError, "cliques must be provided as a Python sequence");
				return 0;
			}

			PyObject* cliques = PySequence_Fast(_arr, "cliques must be provided as a Python sequence");
			if (cliques == NULL)
				return 0;

			size_t _w = 0;
			const size_t _nc = (size_t) PySequence_Fast_GET_SIZE(cliques);
			for ( size_t i = 0; i<_nc; ++i ){
				PyObject* C = PySequence_Fast(PySequence_Fast_GET_ITEM(cliques, i), "each clique must be a Python sequence");
				if (C == NULL) {
					Py_DECREF(cliques);
					return 0;
				}
				const size_t Clen = (size_t) PySequence_Fast_GET_SIZE(C);
				if ( Clen > _w )
					_w = Clen;
				Py_DECREF(C);
			}

			// NATIVE::Graph takes ownership of _C and releases it with free(),
			// so it must be malloc-allocated (NOT new[]).
			size_t* _C = (size_t*) calloc(_nc * _w, sizeof(size_t));
			if (_C == NULL) {
				PyErr_NoMemory();
				Py_DECREF(cliques);
				return 0;
			}

			for ( size_t i = 0; i<_nc; ++i ){
				PyObject* C = PySequence_Fast(PySequence_Fast_GET_ITEM(cliques, i), "each clique must be a Python sequence");
				if (C == NULL) {
					free(_C);
					Py_DECREF(cliques);
					return 0;
				}
				const size_t Clen = (size_t) PySequence_Fast_GET_SIZE(C);

				for ( size_t vidx = 0; vidx<Clen; ++vidx ){
					const size_t v = PyLong_AsUnsignedLong(PySequence_Fast_GET_ITEM(C, vidx));
					if (PyErr_Occurred()) {
						Py_DECREF(C);
						free(_C);
						Py_DECREF(cliques);
						return 0;
					}
					_C[i * _w + vidx] = v;
				}
				if ( Clen < _w )
					_C[i * _w + Clen] = (size_t)-1;
				Py_DECREF(C);
			}
			auto* graph = new (std::nothrow) NATIVE::Graph<size_t>(_C, n, _nc, _w);
			Py_DECREF(cliques);
			if (graph == NULL)
				PyErr_NoMemory();
			return graph;

		}

		PyArrayObject* arr = (PyArrayObject*)_arr;

		if (PyArray_TYPE(arr) != NPY_UINT64){
			PyErr_SetString(PyExc_TypeError, "adjacency matrix must be a numpy.uint64 array");
			return 0;
		}

		const int nd = PyArray_NDIM(arr);
		if (nd != 2){
			PyErr_SetString(PyExc_TypeError, "adjacency matrix must be a 2-d array");
			return 0;
		}

		const long n0 = PyArray_DIM(arr, 0);
		const long n1 = PyArray_DIM(arr, 1);

		if (n0 != n1){
			PyErr_SetString(PyExc_TypeError, "adjacency matrix must be a square matrix");
			return 0;
		}

		size_t *A = (size_t*)PyArray_DATA(arr);
		if (PyErr_Occurred())
			return 0;

		return new NATIVE::Graph<size_t>(A, n0);
	}

	// The generic engine option ('engine_opt'): the engine-specific tuning
	// parameter beside 'budget' -- Chebyshev degree for sqm, temperature count
	// for ais/ais_block, thinning interval for gibbs, frontier-width cap
	// for ve. The old name 'degree' (from SQM) is accepted as a deprecated alias.
	static size_t get_engine_opt(PyObject* args, PyObject* kwargs){
		PyObject* zero = PyLong_FromUnsignedLong(0);
		size_t val = PyLong_AsUnsignedLong( getNamed(c_engine_opt, args, kwargs, 98, zero) );
		if ( val == 0 ) {
			const size_t legacy = PyLong_AsUnsignedLong( getNamed(c_degree, args, kwargs, 98, zero) );
			if ( legacy != 0 ) {
				PyErr_WarnEx(PyExc_DeprecationWarning,
					"kwarg 'degree' is deprecated; use 'engine_opt' (the engine-specific "
					"option: Chebyshev degree for sqm, temperatures for ais, thinning "
					"for gibbs, frontier-width cap for ve)", 1);
				val = legacy;
			}
		}
		Py_DECREF(zero);
		return val;
	}

	NATIVE::InferenceAlgorithm<size_t,numeric_t> *construct_inference(std::string infer, NATIVE::AbstractGraph<size_t>* G, const size_t* const Y, numeric_t* w, size_t budget, size_t engine_opt = 0, size_t burn = 0, numeric_t cvar = 1, const size_t* constraints = 0, size_t cm = 0, bool direct = false){

		NATIVE::InferenceAlgorithm<size_t,numeric_t> * INF = 0;

		if ( infer == "exact" ) {
			NATIVE::Exact<size_t,numeric_t>* exact = new (std::nothrow) NATIVE::Exact<size_t,numeric_t>(G,Y,g_bitgen,w);
			INF = exact;
		} else if ( infer == "ve" ) {
			// Exact variable elimination (sum-/max-product, greedy min-degree
			// order). ln Z, MAP, and clique marginals are exact at cost
			// 2^O(elimination width) instead of 2^n; observed variables are
			// conditioned exactly (their axes are sliced out of the clique
			// tables). 'engine_opt' (generic engine option, kwarg 'engine_opt') caps
			// the frontier width: a step whose intermediate table would exceed
			// 2^cap entries raises instead of exhausting memory (default 34).
			NATIVE::VE<size_t,numeric_t>* ve = new (std::nothrow) NATIVE::VE<size_t,numeric_t>(G,Y,g_bitgen,w);
			if (ve == NULL) {
				PyErr_NoMemory();
				return NULL;
			}
			ve->setWidthCap(engine_opt);
			INF = ve;
		} else if ( infer == "gibbs" ) {
			// 'budget' = number of samples; 'burn' = burn-in sweeps (default:
			// number of vertices); 'engine_opt' (generic engine option, kwarg
			// 'engine_opt') = thinning interval k: when > 0, infer() runs one
			// persistent chain per thread and keeps every k-th sweep instead
			// of independent restarts. 'cvar' in (0,1]: CVaR aggregation of
			// the Ogata-Tanemura estimator (average only the lowest
			// ceil(cvar*M) exp(-logpot) values; 1 = plain mean).
			NATIVE::GibbsParallel<size_t,numeric_t>* gibbs = new (std::nothrow) NATIVE::GibbsParallel<size_t,numeric_t>(G,Y,g_bitgen,w,burn ? burn : G->vertices(),engine_opt,cvar);
			if (gibbs == NULL) {
				PyErr_NoMemory();
				return NULL;
			}
			gibbs->setMaxIter(budget);
			INF = gibbs;
		} else if ( infer == "sqm" ) {
			// Stochastic Quadrature (SDCC, Piatkowski/Morik ICML 2016).
			// 'budget' = number of samples. Handles arbitrary clique widths.
			// 'optional' = Chebyshev polynomial degree (default 8). The
			// UNCONSTRAINED index-tuple estimator unranks permutations and
			// set-partitions through PXCOMB's precomputed lists, which cover
			// degrees up to 13 (PermutationList<13>); beyond that the enumerator
			// returns NULL (assert is a no-op under NDEBUG), so we cap there.
			// The CONSTRAINT-AWARE path samples the feasible set directly and
			// merely fits a degree-k Chebyshev, so it accepts any degree.
			if (budget == 0)
				budget = 1000;
			const size_t degree = engine_opt ? engine_opt : 8;
			const bool constrained = (constraints != 0 && cm > 0);
			if (degree < 1) {
				PyErr_SetString(PyExc_ValueError, "SQM degree must be >= 1");
				return NULL;
			}
			// The degree cap applies only to the index-tuple estimator. The
			// direct estimator (constrained, or 'direct=True') uses no
			// combinatorial enumerators and accepts any degree.
			if (!constrained && !direct && degree > 13) {
				PyErr_SetString(PyExc_ValueError,
					"unconstrained index-tuple SQM degree must be in 1..13; pass "
					"'direct=True' (or 'constraints=') for the direct estimator, "
					"which has lower variance and supports any degree");
				return NULL;
			}
			NATIVE::SQM<size_t,numeric_t>* sqm = new (std::nothrow) NATIVE::SQM<size_t,numeric_t>(G,Y,g_bitgen,w,degree);
			if (sqm == NULL) {
				PyErr_NoMemory();
				return NULL;
			}
			sqm->setMaxIter(budget);
			sqm->setDirect(direct);
			// optional GF(2) hard constraints (constraint-aware SDCC): cm x (n+1)
			// row-major matrix, columns 0..n-1 the coefficients, column n the
			// parity. Restricts the moment sums to the feasible set F.
			if (constraints != 0 && cm > 0) {
				if (!sqm->setConstraints(constraints, cm)) {
					delete sqm;
					PyErr_SetString(PyExc_ValueError,
						"SQM constraints require binary variables and a feasible GF(2) system");
					return NULL;
				}
			}
			INF = sqm;
		} else if ( infer == "ais" || infer == "ais_block" ) {
			// Annealed importance sampling (Neal 2001); 'budget' = number of
			// independent annealing chains; 'engine_opt' (generic engine option,
			// kwarg 'engine_opt') = number of temperatures (default 200).
			// 'ais_block' uses the clique-block Gibbs transition kernel
			// (joint resampling of each clique's variable group -- crosses
			// constraint basins that trap single-site moves).
			if (budget == 0)
				budget = 64;
			const size_t K = engine_opt ? engine_opt : 200;
			NATIVE::AIS<size_t,numeric_t>* ais = new (std::nothrow) NATIVE::AIS<size_t,numeric_t>(G,Y,g_bitgen,w,K,infer == "ais_block");
			if (ais == NULL) {
				PyErr_NoMemory();
				return NULL;
			}
			ais->setMaxIter(budget);
			INF = ais;
		} else if ( infer == "kikuchi" ) {
			// budget = max message-passing sweeps (loopy path only; an
			// acyclic junction graph is exact in two passes and ignores it).
			if(budget == 0)
				budget = 100;
			NATIVE::Kikuchi<size_t,numeric_t>* kikuchi = new (std::nothrow) NATIVE::Kikuchi<size_t,numeric_t>(G,Y,g_bitgen,w);
			if (kikuchi == NULL) {
				PyErr_NoMemory();
				return NULL;
			}
			kikuchi->setMaxIter(budget);
			INF = kikuchi;
		} else {
			PyErr_Format(PyExc_ValueError,
				"unknown inference engine '%s' (expected one of: exact, ve, "
				"kikuchi, gibbs, sqm, ais, ais_block)",
				infer.c_str());
			return NULL;
		}
		if (INF == NULL)
			PyErr_NoMemory();

		return INF;
	}

	NATIVE::AbstractMRF<size_t,numeric_t>* construct_mrf(std::string model, NATIVE::InferenceAlgorithm<size_t,numeric_t> *INF, bool* dim_lock = 0){

		auto* P =  new (std::nothrow) NATIVE::MRF<size_t,numeric_t>(INF);
		if (P == NULL) {
			PyErr_NoMemory();
			return NULL;
		}
		
		if ( dim_lock )
			P->set_dim_lock(dim_lock);

		return P;
	}

	void deconstruct_model(PyObject * model_capsule) {
		// std::cout << "DEBUG: DECONSTRUCTING CAPSULE " << model_capsule << " (REFCOUNT = " << Py_REFCNT(model_capsule) << ")" << std::endl;
		NATIVE::Model<size_t, numeric_t>* model = (NATIVE::Model<size_t, numeric_t>*) PyCapsule_GetPointer(model_capsule, "model");
		delete model;
	}

	// Build the QUBO matrix whose minimizer is the MAP state of the model.
	// One binary variable q_i per model parameter i (= clique-state pair);
	// the energy is E(q) = q^T Q q with symmetric Q:
	//   Q[i][i] = -w_i - A      (energy + the linear part of the exactly-one
	//                            constraint (sum_{i in C} q_i - 1)^2, which
	//                            also rewards selecting a state per clique)
	//   Q[i][j] = A             (i != j in the SAME clique: one-hot)
	//   Q[i][j] = P             (i, j in different cliques whose decoded
	//                            states DISAGREE on a shared vertex)
	//   Q[i][j] = 0             (otherwise)
	// With A = P large enough (default: 1 + 2 * sum_C max_x |w_C(x)|, an
	// upper bound on any achievable energy gain), the minimizer selects
	// exactly one state per clique, consistent across cliques, maximizing
	// sum_C w_C(x_C) -- i.e. the MAP state.
	// Shared setup for the QUBO builders: parse the model capsule, build the
	// per-weight-index clique id (wrev) and decoded clique vertex state
	// (wstate, stored order, first vertex least significant) tables, and
	// resolve the constraint penalty (explicit kwarg or the auto bound
	// 1 + 2 * sum_C max_x |w_C(x)|). Returns false with a Python error set.
	static bool qubo_setup(PyObject *args, PyObject *kwargs,
	                       NATIVE::Model<size_t, numeric_t>*& model,
	                       size_t*& wrev, size_t*& wstate, size_t& width,
	                       numeric_t& penalty) {
		model = NULL;
		wrev = NULL;
		wstate = NULL;

		PyObject *model_capsule = getNamed(c_model, args, kwargs, 0);
		if ( !PyCapsule_IsValid(model_capsule,"model") ){
			PyErr_SetString(PyExc_TypeError, "model invalid");
			return false;
		}
		model = (NATIVE::Model<size_t, numeric_t>*) PyCapsule_GetPointer(model_capsule, "model");
		if (model == NULL){
			PyErr_SetString(PyExc_TypeError, "model not provided");
			return false;
		}

		const size_t* Y = model->engine()->getStateSpaces();
		const size_t num_cliques = model->graph()->num_cliques();
		const size_t d = model->mrf()->dim();
		const numeric_t* w = model->engine()->getParameters();

		width = model->graph()->clique_width();
		wrev = allocate_array<size_t>(d);
		wstate = allocate_zeroed_array<size_t>(d*width);
		if (wrev == NULL || wstate == NULL) {
			delete[] wrev;
			delete[] wstate;
			wrev = wstate = NULL;
			return false;
		}
		for ( size_t c=0; c<num_cliques; ++c ) {
			const size_t* Cv = model->graph()->clique(c);
			const size_t  nC = model->graph()->clique_len(c);
			const size_t woff = model->engine()->weightOffset(c);
			const size_t YC = model->engine()->cliqueStateSpace(c);
			for ( size_t i=woff; i<woff+YC; ++i ) {
				wrev[i] = c;
				size_t rest = i - woff;
				for ( size_t vidx=0; vidx<nC; ++vidx ) {
					wstate[i*width+vidx] = rest % Y[Cv[vidx]];
					rest /= Y[Cv[vidx]];
				}
			}
		}

		penalty = 0;
		PyObject* pen = getNamed(c_penalty, args, kwargs, 1);
		if ( pen != NULL && pen != Py_None ) {
			penalty = PyFloat_AsDouble(pen);
			if (PyErr_Occurred()) {
				delete[] wrev;
				delete[] wstate;
				wrev = wstate = NULL;
				return false;
			}
		} else {
			numeric_t bound = 0;
			for ( size_t c=0; c<num_cliques; ++c ) {
				const size_t woff = model->engine()->weightOffset(c);
				const size_t YC = model->engine()->cliqueStateSpace(c);
				numeric_t mx = 0;
				for ( size_t i=woff; i<woff+YC; ++i )
					mx = std::max(mx, (numeric_t)fabs(w[i]));
				bound += mx;
			}
			penalty = 1 + 2*bound;
		}
		return true;
	}

	// do the decoded states of weight indices i and j (from DIFFERENT
	// cliques) disagree on a shared vertex?
	static inline bool qubo_disagree(NATIVE::AbstractGraph<size_t>* G,
	                                 const size_t* wrev, const size_t* wstate,
	                                 const size_t width,
	                                 const size_t i, const size_t j) {
		const size_t  C1 = wrev[i];
		const size_t  C2 = wrev[j];
		const size_t* C1v = G->clique(C1);
		const size_t* C2v = G->clique(C2);
		const size_t  n1 = G->clique_len(C1);
		const size_t  n2 = G->clique_len(C2);
		const size_t* st1 = wstate + i*width;
		const size_t* st2 = wstate + j*width;
		for ( size_t a=0; a<n1; ++a )
			for ( size_t b=0; b<n2; ++b )
				if ( C1v[a]==C2v[b] && st1[a]!=st2[b] )
					return true;
		return false;
	}

	PyObject *qugm_qubo(PyObject *self, PyObject *args, PyObject *kwargs) {

		NATIVE::Model<size_t, numeric_t>* model = NULL;
		size_t *wrev = NULL, *wstate = NULL;
		size_t width = 0;
		numeric_t penalty = 0;
		if ( !qubo_setup(args, kwargs, model, wrev, wstate, width, penalty) )
			return NULL;

		const size_t d = model->mrf()->dim();
		const numeric_t* w = model->engine()->getParameters();

		const npy_intp dims[2] = {(npy_intp)d, (npy_intp)d};
		PyArrayObject* Qarr = new_array_or_null(2, dims, npy_t);
		if (Qarr == NULL) {
			delete[] wrev;
			delete[] wstate;
			return NULL;
		}
		numeric_t* Q = (numeric_t*)PyArray_DATA(Qarr);
		std::memset(Q,0,sizeof(numeric_t)*d*d);

		for ( size_t i=0; i<d; ++i )
			Q[i*d+i] = -w[i] - penalty;

#pragma omp parallel for schedule(dynamic)
		for ( long long i=0; i<(long long)d; ++i ) {
			for ( size_t j=i+1; j<d; ++j ) {
				numeric_t val = 0;
				if ( wrev[i] == wrev[j] )
					val = penalty; // one-hot: at most one state per clique
				else if ( qubo_disagree(model->graph(), wrev, wstate, width, i, j) )
					val = penalty; // shared-vertex disagreement
				if ( val != 0 ) {
					Q[i*d+j] = val;
					Q[j*d+i] = val;
				}
			}
		}

		delete[] wrev;
		delete[] wstate;
		return (PyObject*)Qarr;
	}

	// Sparse (COO upper-triangle) variant of qugm_qubo. Returns a tuple
	// (rows, cols, vals) encoding the UPPER-TRIANGULAR dict-style QUBO
	// (annealer convention): E(q) = sum_{i<=j} D_ij q_i q_j. Off-diagonal
	// entries therefore carry 2*penalty (the symmetric-matrix energy counts
	// every pair twice), so both variants define the identical energy and
	// the identical minimizer.
	PyObject *qugm_qubo_sparse(PyObject *self, PyObject *args, PyObject *kwargs) {

		NATIVE::Model<size_t, numeric_t>* model = NULL;
		size_t *wrev = NULL, *wstate = NULL;
		size_t width = 0;
		numeric_t penalty = 0;
		if ( !qubo_setup(args, kwargs, model, wrev, wstate, width, penalty) )
			return NULL;

		const size_t d = model->mrf()->dim();
		const numeric_t* w = model->engine()->getParameters();

		std::vector<npy_int64> rows, cols;
		std::vector<numeric_t> vals;
		rows.reserve(4*d);
		cols.reserve(4*d);
		vals.reserve(4*d);

		for ( size_t i=0; i<d; ++i ) {
			rows.push_back((npy_int64)i);
			cols.push_back((npy_int64)i);
			vals.push_back(-w[i] - penalty);
			for ( size_t j=i+1; j<d; ++j ) {
				bool hit = (wrev[i] == wrev[j]);
				if ( !hit )
					hit = qubo_disagree(model->graph(), wrev, wstate, width, i, j);
				if ( hit ) {
					rows.push_back((npy_int64)i);
					cols.push_back((npy_int64)j);
					vals.push_back(2*penalty);
				}
			}
		}

		delete[] wrev;
		delete[] wstate;

		const npy_intp nnz = (npy_intp)vals.size();
		PyArrayObject* R = new_array_or_null(1, &nnz, NPY_INT64);
		PyArrayObject* C = new_array_or_null(1, &nnz, NPY_INT64);
		PyArrayObject* V = new_array_or_null(1, &nnz, npy_t);
		if (R == NULL || C == NULL || V == NULL) {
			Py_XDECREF(R);
			Py_XDECREF(C);
			Py_XDECREF(V);
			return NULL;
		}
		std::memcpy(PyArray_DATA(R), rows.data(), sizeof(npy_int64)*nnz);
		std::memcpy(PyArray_DATA(C), cols.data(), sizeof(npy_int64)*nnz);
		std::memcpy(PyArray_DATA(V), vals.data(), sizeof(numeric_t)*nnz);

		PyObject* res = PyTuple_Pack(3, (PyObject*)R, (PyObject*)C, (PyObject*)V);
		Py_DECREF(R);
		Py_DECREF(C);
		Py_DECREF(V);
		return res;
	}

	PyObject * qugm_construct_model(PyObject *self, PyObject *args, PyObject *kwargs) {
	
		PyObject *clique_list = getNamed(c_cliques, args, kwargs, 0);
		if ( !clique_list ) {
			PyErr_SetString(PyExc_TypeError, "Clique structure ('cliques') must be provided.");
			return 0;
		}
		PyArrayObject *nstates = (PyArrayObject*) getNamed(c_nstates, args, kwargs, 1);
		if ( !nstates ) {
			PyErr_SetString(PyExc_TypeError, "Vertex state-spaces ('nstates') must be provided.");
			return 0;
		}

		std::string inference_name = getNamedString(c_inference, args, kwargs, 3, "kikuchi");
		if (PyErr_Occurred())
			return NULL;

		if (PyArray_TYPE(nstates) != NPY_UINT64 || PyArray_NDIM(nstates) != 1 || !PyArray_IS_C_CONTIGUOUS(nstates)) {
			PyErr_SetString(PyExc_TypeError, "nstates must be a 1-d C-contiguous numpy.uint64 array");
			return 0;
		}

		const size_t n = (size_t)PyArray_SIZE(nstates);

		// Optional generated structure: 'clique' (default, from clique_list),
		// 'full', 'chain', 'star', 'grid', 'circle'. For generated graphs the
		// number of vertices is taken from len(nstates).
		std::string structure = getNamedString(c_structure, args, kwargs, 99, "clique");
		if (PyErr_Occurred())
			return NULL;

		// Validate custom cliques up front: every vertex must be in [0, n) and
		// every cardinality >= 1, and the per-clique joint state-space product
		// must not overflow (silent overflow would mis-size weight buffers and
		// corrupt memory). Generated structures (chain/grid/...) are pairwise
		// and in-range by construction, so only 'clique' needs checking.
		if (structure == "clique") {
			const uint64_t* Yd = (const uint64_t*)PyArray_DATA(nstates);
			const unsigned long long LIMIT = 1ULL << 63;
			PyObject* seq = PySequence_Fast(clique_list,
				"cliques must be a sequence of vertex lists");
			if (!seq)
				return NULL;
			const Py_ssize_t ncl = PySequence_Fast_GET_SIZE(seq);
			for (Py_ssize_t ci = 0; ci < ncl; ++ci) {
				PyObject* cseq = PySequence_Fast(
					PySequence_Fast_GET_ITEM(seq, ci),
					"each clique must be a sequence of vertex indices");
				if (!cseq) { Py_DECREF(seq); return NULL; }
				const Py_ssize_t clen = PySequence_Fast_GET_SIZE(cseq);
				unsigned long long prod = 1;
				for (Py_ssize_t k = 0; k < clen; ++k) {
					const long long v = PyLong_AsLongLong(
						PySequence_Fast_GET_ITEM(cseq, k));
					if (v == -1 && PyErr_Occurred()) {
						Py_DECREF(cseq); Py_DECREF(seq); return NULL; }
					if (v < 0 || (size_t)v >= n) {
						PyErr_Format(PyExc_ValueError,
							"clique %zd references vertex %lld out of range [0, %zu)",
							ci, v, n);
						Py_DECREF(cseq); Py_DECREF(seq); return NULL;
					}
					const unsigned long long yv = (unsigned long long)Yd[v];
					if (yv < 1) {
						PyErr_Format(PyExc_ValueError,
							"vertex %lld has invalid cardinality 0", v);
						Py_DECREF(cseq); Py_DECREF(seq); return NULL;
					}
					if (prod > LIMIT / yv) {
						PyErr_Format(PyExc_ValueError,
							"clique %zd joint state-space exceeds 2^63", ci);
						Py_DECREF(cseq); Py_DECREF(seq); return NULL;
					}
					prod *= yv;
				}
				Py_DECREF(cseq);
			}
			Py_DECREF(seq);
		}

		std::unique_ptr<NATIVE::AbstractGraph<size_t>> G(construct_graph(clique_list, structure, n));
		if (!G)
			return NULL;

		PyObject* bud = PyLong_FromUnsignedLong(G->num_cliques()-1);
		size_t budget = PyLong_AsUnsignedLong( getNamed(c_budget, args, kwargs, 4, bud) );
		Py_DECREF(bud);

		// engine-specific options: 'engine_opt' (SQM Chebyshev degree / AIS
		// temperatures / Gibbs thinning interval) and 'burn' (Gibbs burn-in)
		PyObject* zero = PyLong_FromUnsignedLong(0);
		size_t degree = get_engine_opt(args, kwargs);
		size_t burn = PyLong_AsUnsignedLong( getNamed(c_burn, args, kwargs, 97, zero) );
		Py_DECREF(zero);
		numeric_t cvar = 1;
		PyObject* cv = getNamed(c_cvar, args, kwargs, 96);
		if ( cv != NULL && cv != Py_None )
			cvar = PyFloat_AsDouble(cv);
		if (PyErr_Occurred())
			return NULL;

		bool *dim_lock = 0;
		PyArrayObject *pydimlock = (PyArrayObject*) getNamed(c_lock, args, kwargs, 5);
		if (pydimlock)
			dim_lock = (bool*)PyArray_DATA(pydimlock);

		size_t *Y = (size_t*)PyArray_DATA(nstates);

		const size_t wdim = NATIVE::calcDim(G.get(),Y);

		const npy_intp _t = {(long) wdim};
		PyArrayObject* weights = new_array_or_null(1, &_t, npy_t);
		if (weights == NULL)
			return NULL;
		numeric_t* w = (numeric_t*)PyArray_DATA(weights);

		std::memset(w,0,sizeof(numeric_t)*wdim);

		bool sqm_direct = false;
		PyObject* pdir = getNamed(c_direct, args, kwargs, 94);
		if ( pdir != NULL && pdir != Py_None )
			sqm_direct = (PyObject_IsTrue(pdir) == 1);
		auto* INF = construct_inference(inference_name,G.get(),Y,w,budget,degree,burn,cvar,0,0,sqm_direct);
		if (INF == NULL) {
			Py_DECREF(weights);
			return NULL;
		}
		auto* P = construct_mrf("mrf",INF,dim_lock);
		if (P == NULL) {
			delete INF;
			Py_DECREF(weights);
			return NULL;
		}

		auto* model = new (std::nothrow) NATIVE::Model<size_t, numeric_t>(G.release(),P,INF);
		if (model == NULL) {
			delete P;
			delete INF;
			Py_DECREF(weights);
			PyErr_NoMemory();
			return NULL;
		}

		model->set_weights(weights);
		Py_DECREF(weights); // because set_weights increases refcount by 1 and weights already has refcount 1
		model->set_nstates(nstates);

		model->set_engine_name(inference_name);

		PyObject* res = PyCapsule_New(model, "model", deconstruct_model);
		if (res == NULL) {
			delete model;
			return NULL;
		}
		// std::cout << "DEBUG: CONSTRUCTED CAPSULE " << res << " (REFCOUNT = " << Py_REFCNT(res) << ")" << std::endl;
		return res;
	}


	PyObject *qugm_select_inference(PyObject *self, PyObject *args, PyObject *kwargs){
		PyObject *model_capsule = getNamed(c_model, args, kwargs, 0);

		if ( !PyCapsule_IsValid(model_capsule,"model") ){
			PyErr_SetString(PyExc_TypeError, "model invalid");
			return 0;
		}

		NATIVE::Model<size_t, numeric_t>* model = (NATIVE::Model<size_t, numeric_t>*) PyCapsule_GetPointer(model_capsule, "model");
		
		
		if (model == NULL){
			PyErr_SetString(PyExc_TypeError, "model not provided");
			return 0;
		}

		std::string inference_name = getNamedString(c_inference, args, kwargs, 1, "kikuchi");
		if (PyErr_Occurred())
			return NULL;

		PyObject* bud = PyLong_FromUnsignedLong(model->graph()->num_cliques()-1);
		size_t budget = PyLong_AsUnsignedLong( getNamed(c_budget, args, kwargs, 2, bud) );
		Py_DECREF(bud);

		PyObject* zero = PyLong_FromUnsignedLong(0);
		size_t degree = get_engine_opt(args, kwargs);
		Py_DECREF(zero);
		if (PyErr_Occurred())
			return NULL;

		// 'direct=True' selects the low-variance direct quadrature estimator for
		// SQM (instead of the index-tuple moment estimator).
		bool direct = false;
		PyObject* pdir = getNamed(c_direct, args, kwargs, 94);
		if (pdir != NULL && pdir != Py_None)
			direct = (PyObject_IsTrue(pdir) == 1);

		numeric_t* w = (numeric_t*)PyArray_DATA((PyArrayObject*)model->weights());

		const size_t* Y = model->engine()->getStateSpaces();

		// optional GF(2) hard constraints for constraint-aware SQM: a 2D integer
		// array of shape (m, n+1) -- columns 0..n-1 the GF(2) coefficients of
		// each vertex, column n the parity bit.
		const size_t* constraints = 0;
		size_t cm = 0;
		PyArrayObject* pycon = (PyArrayObject*) getNamed(c_constraints, args, kwargs, 95);
		if (pycon != NULL && (PyObject*)pycon != Py_None) {
			PyArrayObject* conarr = (PyArrayObject*) PyArray_FROM_OTF(
				(PyObject*)pycon, NPY_UINT64, NPY_ARRAY_IN_ARRAY);
			if (conarr == NULL)
				return NULL;
			if (PyArray_NDIM(conarr) != 2 ||
				(size_t)PyArray_DIM(conarr,1) != (size_t)model->graph()->vertices()+1) {
				Py_DECREF(conarr);
				PyErr_SetString(PyExc_ValueError,
					"constraints must have shape (m, n+1) with n = number of vertices");
				return NULL;
			}
			cm = (size_t)PyArray_DIM(conarr,0);
			constraints = (const size_t*)PyArray_DATA(conarr);
			// conarr is leaked intentionally for the lifetime of this call; the
			// SQM copies the matrix into its own GF(2) store, so free it after.
			NATIVE::InferenceAlgorithm<size_t,numeric_t>* INF = construct_inference(
				inference_name,model->graph(),Y,w,budget,degree,0,1,constraints,cm,direct);
			Py_DECREF(conarr);
			if (INF == NULL)
				return NULL;
			delete model->engine();
			model->set_engine(INF, inference_name);
			return py_none();
		}

		NATIVE::InferenceAlgorithm<size_t,numeric_t>* INF = construct_inference(inference_name,model->graph(),Y,w,budget,degree,0,1,0,0,direct);
		if (INF == NULL)
			return NULL;

		delete model->engine();
		model->set_engine(INF, inference_name);

		return py_none();
	}


	PyObject *qugm_weights(PyObject *self, PyObject *args, PyObject *kwargs){
		PyObject *model_capsule = getNamed(c_model, args, kwargs, 0);

		if ( !PyCapsule_IsValid(model_capsule,"model") ){
			PyErr_SetString(PyExc_TypeError, "model invalid");
			return 0;
		}

		NATIVE::Model<size_t, numeric_t>* model = (NATIVE::Model<size_t, numeric_t>*) PyCapsule_GetPointer(model_capsule, "model");
		
		
		if (model == NULL){
			PyErr_SetString(PyExc_TypeError, "model not provided");
			return 0;
		}

		if ( !model->weights()) {
			return py_none();
		}

		return Py_NewRef(model->weights());
	}
	

	
	

	
	// Run engine inference with the GIL released, converting any C++ exception into a
	// flag + message so qugm_infer can raise a Python error instead of letting
	// the exception cross the C API boundary (which would abort the process).
	static bool infer_guarded(NATIVE::Model<size_t, numeric_t>* model,
	                          size_t mode, std::string& emsg) {
		bool ok = true;
		Py_BEGIN_ALLOW_THREADS
		try {
			model->engine()->infer(mode);
		} catch (const std::exception& e) {
			ok = false; emsg = e.what();
		} catch (...) {
			ok = false; emsg = "unknown inference error";
		}
		Py_END_ALLOW_THREADS
		return ok;
	}

	PyObject *qugm_infer(PyObject *self, PyObject *args, PyObject *kwargs){
		PyObject *model_capsule = getNamed(c_model, args, kwargs, 0);

		if ( !PyCapsule_IsValid(model_capsule,"model") ){
			PyErr_SetString(PyExc_TypeError, "model invalid");
			return 0;
		}

		NATIVE::Model<size_t, numeric_t>* model = (NATIVE::Model<size_t, numeric_t>*) PyCapsule_GetPointer(model_capsule, "model");
		
		
		if (model == NULL){
			PyErr_SetString(PyExc_TypeError, "model not provided");
			return 0;
		}

		PyArrayObject *_obs = (PyArrayObject*) getNamed(c_observed, args, kwargs, 1);

		bool extracted_obs = false;
		if ( _obs == NULL ) {
			_obs = extractObserved<NPY_DOUBLE, double>(args, kwargs, model->graph()->vertices(), model->engine()->getStateSpaces());
			extracted_obs = true;
		}

		std::string mode = getNamedString(c_task, args, kwargs, 2, "marginals");
		if (PyErr_Occurred()) {
			if ( extracted_obs && _obs != NULL )
				Py_DECREF(_obs);
			return NULL;
		}

		model->engine()->clear();

		if (_obs != 0) {
			if (PyArray_TYPE(_obs) != npy_t){
				PyErr_SetString(PyExc_TypeError, "Array 'observed' must be a numpy.numeric_t array.");
				return 0;
			}
			
            if ( !PyArray_IS_C_CONTIGUOUS(_obs)) {
		        PyErr_SetString(PyExc_TypeError, "obs must be C-CONTIGUOUS");
		        return 0;		
	        }
			
			numeric_t* X = (numeric_t*)PyArray_DATA(_obs);

			for ( size_t i=0; i<model->graph()->vertices(); ++i ){
				model->engine()->observe(i, X[i]);
			}

			if ( extracted_obs )
				Py_DECREF(_obs);
		}

		PyObject* result = 0;

		if ( mode == "map" ) {
			const long int _n = model->graph()->vertices();
			const npy_intp _t = {(long) _n};
			result = (PyObject*) new_array_or_null(1, &_t, NPY_UINT64);
			if (result == NULL)
				return NULL;

			// no Python callback is used here, so release the GIL for the
			// duration of the (potentially long) inference -- lets other
			// Python threads run a concurrent inference / model.
			std::string emsg;
			if (!infer_guarded(model, NATIVE::InferenceAlgorithm<size_t,numeric_t>::MAP, emsg)) {
				Py_DECREF(result);
				PyErr_SetString(PyExc_RuntimeError, emsg.c_str());
				return NULL;
			}
			size_t* X = (size_t*)PyArray_DATA((PyArrayObject*)result);
			model->engine()->MM(X);

		} else if ( mode == "vertex_marginals" ) {
			size_t Ysum = 0;
			for ( size_t v=0; v<model->graph()->vertices(); ++v ) {
				Ysum += model->engine()->stateSpace(v);
			}

			const long int _n = Ysum;
			const npy_intp _t = {(long) _n};
			result = (PyObject*) new_array_or_null(1, &_t, npy_t);
			if (result == NULL)
				return NULL;

			std::string emsg;
			if (!infer_guarded(model, NATIVE::InferenceAlgorithm<size_t,numeric_t>::MARGINALS, emsg)) {
				Py_DECREF(result);
				PyErr_SetString(PyExc_RuntimeError, emsg.c_str());
				return NULL;
			}
			numeric_t* X = (numeric_t*)PyArray_DATA((PyArrayObject*)result);
			model->engine()->MMP(X);

		} else if ( mode == "marginals" ) {
			const long int _n = model->mrf()->dim();
			const npy_intp _t = {(long) _n};
			result = (PyObject*) new_array_or_null(1, &_t, npy_t);
			if (result == NULL)
				return NULL;

			numeric_t* P = (numeric_t*)PyArray_DATA((PyArrayObject*)result);

			std::string emsg;
			if (!infer_guarded(model, NATIVE::InferenceAlgorithm<size_t,numeric_t>::MARGINALS, emsg)) {
				Py_DECREF(result);
				PyErr_SetString(PyExc_RuntimeError, emsg.c_str());
				return NULL;
			}
			size_t idx = 0;
			const size_t m = model->graph()->num_cliques();
			for ( size_t i=0; i<m; ++i) {
				const size_t CY = model->engine()->cliqueStateSpace(i);

				for ( size_t y = 0; y < CY; ++y ){
					numeric_t p = 0;
					numeric_t Z = 0;
					model->engine()->clique_marginal(i, y, p, Z);
					P[idx++] = p/Z;
				}
			}

		} else if ( mode == "partition" ) {
			std::string emsg;
			if (!infer_guarded(model, NATIVE::InferenceAlgorithm<size_t,numeric_t>::PARTITION, emsg)) {
				PyErr_SetString(PyExc_RuntimeError, emsg.c_str());
				return NULL;
			}
			const numeric_t lnZ = model->engine()->A();
			result = PyFloat_FromDouble(lnZ);

		} else {
			result = py_none();
		}

		return result;
	}


	
	PyObject *qugm_nstates(PyObject *self, PyObject *args, PyObject *kwargs){
	
		PyObject *model_capsule = getNamed(c_model, args, kwargs);
		if (model_capsule) {
			if ( !PyCapsule_IsValid(model_capsule,"model") ){
				PyErr_SetString(PyExc_TypeError, "model invalid");
				return 0;
			}

			NATIVE::Model<size_t, numeric_t>* model = (NATIVE::Model<size_t, numeric_t>*) PyCapsule_GetPointer(model_capsule, "model");

			return Py_NewRef(model->nstates());
		}

		PyErr_SetString(PyExc_TypeError, "model not provided");
		return 0;
	}


	PyObject *qugm_nvars(PyObject *self, PyObject *args, PyObject *kwargs){
		PyObject *model_capsule = getNamed(c_model, args, kwargs, 0);

		if ( !PyCapsule_IsValid(model_capsule,"model") ){
			PyErr_SetString(PyExc_TypeError, "model invalid");
			return 0;
		}

		NATIVE::Model<size_t, numeric_t>* model = (NATIVE::Model<size_t, numeric_t>*) PyCapsule_GetPointer(model_capsule, "model");
		
		if (model == NULL){
			PyErr_SetString(PyExc_TypeError, "model not provided");
			return 0;
		}
	
		const auto* G = model->graph();
		const size_t n = G->vertices();
	
		PyObject* result = PyLong_FromUnsignedLong(n);
		return result;
	}

	PyObject *qugm_cliques(PyObject *self, PyObject *args, PyObject *kwargs){

		PyObject *model_capsule = getNamed(c_model, args, kwargs, 0);

		if ( !PyCapsule_IsValid(model_capsule,"model") ){
			PyErr_SetString(PyExc_TypeError, "model invalid");
			return 0;
		}

		NATIVE::Model<size_t, numeric_t>* model = (NATIVE::Model<size_t, numeric_t>*) PyCapsule_GetPointer(model_capsule, "model");
		
		
		if (model == NULL){
			PyErr_SetString(PyExc_TypeError, "model not provided");
			return 0;
		}

		PyObject* val = NULL;

		PyObject* CLIQUES = PyList_New(0);
		for (size_t i=0; i<model->graph()->num_cliques(); ++i){
			const size_t Clen = model->graph()->clique_len(i);
			const size_t* _C = model->graph()->clique(i);
			PyObject* C = PyList_New(0);

			for ( size_t vidx=0; vidx<Clen; ++vidx ) {
				val = PyLong_FromUnsignedLong(_C[vidx]);
				PyList_Append(C, val);
			}
			PyList_Append(CLIQUES, C);
		}

		if (PyErr_Occurred())
		    return NULL;

		return CLIQUES;
	}

	static PyMethodDef methods[] = {
		{"infer", (PyCFunction)qugm_infer, METH_VARARGS | METH_KEYWORDS, "Run inference."},
		{"select_infer", (PyCFunction)qugm_select_inference, METH_VARARGS | METH_KEYWORDS, "Select inference method."},
		{"model", (PyCFunction)qugm_construct_model, METH_VARARGS | METH_KEYWORDS, "Create new model."},
		{"cliques", (PyCFunction)qugm_cliques, METH_VARARGS | METH_KEYWORDS, "Create new model."},
		{"nstates", (PyCFunction)qugm_nstates, METH_VARARGS | METH_KEYWORDS, "Compute vertex states spaces from data."},
		{"nvars", (PyCFunction)qugm_nvars, METH_VARARGS | METH_KEYWORDS, "Return number of variables."},
		{"weights", (PyCFunction)qugm_weights, METH_VARARGS | METH_KEYWORDS, "Get the weight vector (if any)."},
		{"seed", (PyCFunction)qugm_seed, METH_VARARGS | METH_KEYWORDS, "Seed the module RNG for reproducible sampling and inference."},
		{"qubo", (PyCFunction)qugm_qubo, METH_VARARGS | METH_KEYWORDS, "QUBO matrix whose minimizer is the MAP state of the model."},
		{"qubo_sparse", (PyCFunction)qugm_qubo_sparse, METH_VARARGS | METH_KEYWORDS, "Sparse COO upper-triangle QUBO (rows, cols, vals)."},
		{0, 0, 0, 0}
	};

	static struct PyModuleDef module = {
		PyModuleDef_HEAD_INIT, "qugm_native", 0, -1, methods
	};

	PyMODINIT_FUNC PyInit_qugm_native() {
//#if defined(_MSC_VER)
//		omp_set_num_threads(4);
//#endif	
		import_array();

		PyObject *nprand = PyImport_ImportModule( "numpy.random" );
		if (nprand == NULL)
			return NULL;
		PyObject *def_rng = PyObject_GetAttrString(nprand, "default_rng");
		if (def_rng == NULL) {
			Py_DECREF(nprand);
			return NULL;
		}
		PyObject *pyDefRng = PyObject_CallNoArgs(def_rng);
		Py_DECREF(def_rng);
		if (pyDefRng == NULL) {
			Py_DECREF(nprand);
			return NULL;
		}
		PyObject *bit_generator = PyObject_GetAttrString(pyDefRng, "bit_generator");
		// Keep the numpy Generator alive for the module's lifetime: it owns the
		// BitGenerator whose bitgen_t* backs the global engine g_bitgen. Releasing it
		// here leaves g_bitgen dangling (use-after-free once Python GC runs).
		g_default_rng = pyDefRng; // intentionally retained, not decref'd
		if (bit_generator == NULL) {
			Py_DECREF(nprand);
			return NULL;
		}
		PyObject *bitgen_capsule = PyObject_GetAttrString(bit_generator, "capsule");
		Py_DECREF(bit_generator);
		Py_DECREF(nprand);
		if (bitgen_capsule == NULL)
			return NULL;
		g_bitgen = (bitgen_t*) PyCapsule_GetPointer(bitgen_capsule, "BitGenerator");
		Py_DECREF(bitgen_capsule);
		if (g_bitgen == NULL)
			return NULL;

		return PyModule_Create(&module);
	}
