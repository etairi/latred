/* xcheck: checks the result of a lattice reduction with FLINT only, independently of latred.

     xcheck INPUT OUTPUT [--transform U] [--hnf] [--no-lattice] [--no-lll] [--exact]
            [--delta D] [--eta E]
     xcheck --version

   INPUT and OUTPUT are bases in fplll's text format, one basis vector per row. xcheck prints one
   line of JSON and exits with status 0 when every check it ran passed, 1 when one failed or could
   not be decided, and 2 on a usage error or an unreadable file.

   LLL conditions ("lll"). Whether OUTPUT is (delta, eta)-LLL-reduced, delta = 0.99 and eta = 0.51
   by default: |mu_ij| <= eta for all i > j and (delta - mu_{i,i-1}^2) |b*_{i-1}|^2 <= |b*_i|^2.
   "certified_d", "certified_mpfr128" and "certified_mpfr512" are proofs: FLINT's
   fmpz_lll_is_reduced_d and fmpz_lll_is_reduced_mpfr bound the rounding errors of a floating-point
   Gram-Schmidt orthogonalization with directed rounding, and answer yes only when the conditions
   hold despite them. Otherwise, with --exact, fmpz_mat_is_reduced decides exactly ("exact_true" or
   "exact_false"); without it the answer is "uncertified", which counts as a failure.

   Same lattice ("lattice"). For a q-ary INPUT, with rows q e_j for the q-columns j and rows
   e_c + sum_j a_j e_j otherwise, the lattice is {x : x_j = sum_i x_{c(i)} a_ij mod q for every
   q-column j}, of determinant q^k for k q-rows. OUTPUT generates it exactly when every row of
   OUTPUT satisfies these congruences and |det OUTPUT| = q^k, both checked exactly, for q of any
   size. For a prime q that fits in a machine word, the reduced row echelon forms of INPUT and
   OUTPUT modulo q are compared as well. For any other
   INPUT, and with --hnf for a q-ary one too, the Hermite normal forms of INPUT and OUTPUT are
   computed and compared: they are equal exactly when the lattices are. The Hermite normal form is
   fast on generic lattices and slow on q-ary ones of dimension above about 160.

   Transformation ("transform", with --transform). U INPUT = OUTPUT and det U = +-1, exactly. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <flint/flint.h>
#include <flint/fmpz.h>
#include <flint/fmpz_lll.h>
#include <flint/fmpz_mat.h>
#include <flint/nmod_mat.h>
#include <flint/ulong_extras.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static int is_digit(char c) { return c >= '0' && c <= '9'; }

/* Reads a matrix in fplll's text format, [[a b ...] [c d ...] ...]. Returns 0 on success. */
static int read_mat(const char *path, fmpz_mat_t M)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    if (fseek(f, 0, SEEK_END) != 0)
    {
        fclose(f);
        return -1;
    }
    long len = ftell(f);
    if (len < 0 || fseek(f, 0, SEEK_SET) != 0)
    {
        fclose(f);
        return -1;
    }
    char *buf = malloc(len + 1);
    if (!buf || fread(buf, 1, len, f) != (size_t) len)
    {
        fclose(f);
        free(buf);
        return -1;
    }
    buf[len] = 0;
    fclose(f);
    /* First pass: the shape. */
    slong r = 0, c = -1, k = 0;
    int depth = 0;
    for (char *p = buf; *p;)
    {
        if (*p == '[')
        {
            if (++depth == 2)
                k = 0;
            p++;
        }
        else if (*p == ']')
        {
            if (depth == 2)
            {
                if (c < 0)
                    c = k;
                else if (k != c)
                    goto bad;
                r++;
            }
            depth--;
            p++;
        }
        else if (*p == '-' || is_digit(*p))
        {
            if (depth != 2)
                goto bad;
            k++;
            p++;
            while (is_digit(*p))
                p++;
        }
        else
            p++;
    }
    if (r == 0 || c <= 0)
        goto bad;
    /* Second pass: the entries. */
    fmpz_mat_init(M, r, c);
    slong i = -1, j = 0;
    depth = 0;
    for (char *p = buf; *p;)
    {
        if (*p == '[')
        {
            if (++depth == 2)
            {
                i++;
                j = 0;
            }
            p++;
        }
        else if (*p == ']')
        {
            depth--;
            p++;
        }
        else if (*p == '-' || is_digit(*p))
        {
            char *s = p++;
            while (is_digit(*p))
                p++;
            char save = *p;
            *p = 0;
            int err = fmpz_set_str(fmpz_mat_entry(M, i, j), s, 10);
            *p = save;
            if (err)
            {
                fmpz_mat_clear(M);
                goto bad;
            }
            j++;
        }
        else
            p++;
    }
    free(buf);
    return 0;
bad:
    free(buf);
    return -2;
}

/* Number of nonzero entries of row i, and the column of the last one. */
static slong nonzeros(const fmpz_mat_t B, slong i, slong *col)
{
    slong nz = 0;
    for (slong j = 0; j < B->c; j++)
        if (!fmpz_is_zero(fmpz_mat_entry(B, i, j)))
        {
            nz++;
            *col = j;
        }
    return nz;
}

/* Detects a q-ary basis (see the top of the file). Returns the number k of q-rows and sets q,
   isq[j] (whether column j is a q-column) and idcol[i] (the identity column of row i, -1 for a
   q-row); returns -1 when B does not have that form. */
static slong qary(const fmpz_mat_t B, fmpz_t q, int *isq, slong *idcol)
{
    slong n = B->r, d = B->c, k = 0, col = -1;
    if (n != d)
        return -1;
    int *isid = calloc(d, sizeof(int));
    slong res = -1;
    fmpz_zero(q);
    memset(isq, 0, d * sizeof(int));
    for (slong i = 0; i < n; i++)
    {
        idcol[i] = -1;
        if (nonzeros(B, i, &col) == 1 && !fmpz_is_one(fmpz_mat_entry(B, i, col)))
        {
            if (fmpz_is_zero(q))
                fmpz_set(q, fmpz_mat_entry(B, i, col));
            if (!fmpz_equal(q, fmpz_mat_entry(B, i, col)) || isq[col])
                goto done;
            isq[col] = 1;
            k++;
        }
    }
    if (k == 0 || fmpz_cmp_ui(q, 1) <= 0)
        goto done;
    for (slong i = 0; i < n; i++)
    {
        if (nonzeros(B, i, &col) == 1 && isq[col] && fmpz_equal(q, fmpz_mat_entry(B, i, col)))
            continue;
        /* Exactly one nonzero entry outside the q-columns, equal to 1, in a column of its own. */
        slong cnt = 0;
        for (slong j = 0; j < d; j++)
            if (!isq[j] && !fmpz_is_zero(fmpz_mat_entry(B, i, j)))
            {
                cnt++;
                col = j;
            }
        if (cnt != 1 || !fmpz_is_one(fmpz_mat_entry(B, i, col)) || isid[col])
            goto done;
        isid[col] = 1;
        idcol[i] = col;
    }
    res = k;
done:
    free(isid);
    return res;
}

/* The q-ary check: returns 1 when OUTPUT generates the lattice of INPUT, 0 otherwise. */
static int check_qary(const fmpz_mat_t B, const fmpz_mat_t C, const fmpz_t q, slong k,
                      const int *isq, const slong *idcol)
{
    slong n = B->r, d = B->c, nq = k, ni = n - k;
    int word = fmpz_abs_fits_ui(q);
    /* Rows of OUTPUT in the lattice: X A = Z mod q, with X the entries of OUTPUT in the identity
       columns, A the q-column entries of INPUT's identity rows and Z the entries of OUTPUT in the
       q-columns. In word arithmetic modulo q when q fits in a word, over the integers otherwise. */
    slong *qc = malloc(nq * sizeof(slong));
    for (slong j = 0, c = 0; j < d; j++)
        if (isq[j])
            qc[c++] = j;
    int member = 1;
    if (word)
    {
        ulong p = fmpz_get_ui(q);
        nmod_mat_t X, A, Y, Z;
        nmod_mat_init(X, n, ni, p);
        nmod_mat_init(A, ni, nq, p);
        nmod_mat_init(Y, n, nq, p);
        nmod_mat_init(Z, n, nq, p);
        for (slong i = 0, a = 0; i < n; i++)
        {
            if (idcol[i] < 0)
                continue;
            for (slong r = 0; r < n; r++)
                nmod_mat_entry(X, r, a) = fmpz_fdiv_ui(fmpz_mat_entry(C, r, idcol[i]), p);
            for (slong c = 0; c < nq; c++)
                nmod_mat_entry(A, a, c) = fmpz_fdiv_ui(fmpz_mat_entry(B, i, qc[c]), p);
            a++;
        }
        for (slong r = 0; r < n; r++)
            for (slong c = 0; c < nq; c++)
                nmod_mat_entry(Z, r, c) = fmpz_fdiv_ui(fmpz_mat_entry(C, r, qc[c]), p);
        nmod_mat_mul(Y, X, A);
        member = nmod_mat_equal(Y, Z);
        nmod_mat_clear(X);
        nmod_mat_clear(A);
        nmod_mat_clear(Y);
        nmod_mat_clear(Z);
    }
    else
    {
        fmpz_mat_t X, A, Y;
        fmpz_mat_init(X, n, ni);
        fmpz_mat_init(A, ni, nq);
        fmpz_mat_init(Y, n, nq);
        for (slong i = 0, a = 0; i < n; i++)
        {
            if (idcol[i] < 0)
                continue;
            for (slong r = 0; r < n; r++)
                fmpz_mod(fmpz_mat_entry(X, r, a), fmpz_mat_entry(C, r, idcol[i]), q);
            for (slong c = 0; c < nq; c++)
                fmpz_mod(fmpz_mat_entry(A, a, c), fmpz_mat_entry(B, i, qc[c]), q);
            a++;
        }
        fmpz_mat_mul(Y, X, A);
        for (slong r = 0; r < n && member; r++)
            for (slong c = 0; c < nq && member; c++)
            {
                fmpz *y = fmpz_mat_entry(Y, r, c);
                fmpz_sub(y, y, fmpz_mat_entry(C, r, qc[c]));
                member = fmpz_divisible(y, q);
            }
        fmpz_mat_clear(X);
        fmpz_mat_clear(A);
        fmpz_mat_clear(Y);
    }
    free(qc);
    printf(",\"rows_in_input_lattice\":%s", member ? "true" : "false");

    /* For a prime q that fits in a word, the row spaces modulo q. */
    int same_space = 1;
    if (word && n_is_prime(fmpz_get_ui(q)))
    {
        ulong p = fmpz_get_ui(q);
        nmod_mat_t Bq, Cq;
        nmod_mat_init(Bq, n, d, p);
        nmod_mat_init(Cq, n, d, p);
        fmpz_mat_get_nmod_mat(Bq, B);
        fmpz_mat_get_nmod_mat(Cq, C);
        slong rb = nmod_mat_rref(Bq), rc = nmod_mat_rref(Cq);
        same_space = rb == rc && nmod_mat_equal(Bq, Cq);
        nmod_mat_clear(Bq);
        nmod_mat_clear(Cq);
        printf(",\"rowspace_mod_q\":%s", same_space ? "true" : "false");
    }

    /* The determinant, exactly. */
    fmpz_t det, qk;
    fmpz_init(det);
    fmpz_init(qk);
    fmpz_mat_det(det, C);
    fmpz_abs(det, det);
    fmpz_pow_ui(qk, q, k);
    int same_det = fmpz_equal(det, qk);
    fmpz_clear(det);
    fmpz_clear(qk);
    printf(",\"det_is_q^k\":%s", same_det ? "true" : "false");
    return member && same_space && same_det;
}

static void usage(void)
{
    fprintf(stderr, "usage: xcheck INPUT OUTPUT [--transform U] [--hnf] [--no-lattice] [--no-lll] "
                    "[--exact] [--delta D] [--eta E]\n");
}

int main(int argc, char **argv)
{
    const char *in = NULL, *out = NULL, *tr = NULL;
    int want_hnf = 0, want_lattice = 1, want_lll = 1, exact = 0;
    double delta = 0.99, eta = 0.51;
    if (argc == 2 && !strcmp(argv[1], "--version"))
    {
        printf("xcheck (FLINT %s)\n", flint_version);
        return 0;
    }
    for (int i = 1; i < argc; i++)
    {
        if (!strcmp(argv[i], "--transform") && i + 1 < argc)
            tr = argv[++i];
        else if (!strcmp(argv[i], "--hnf"))
            want_hnf = 1;
        else if (!strcmp(argv[i], "--no-lattice"))
            want_lattice = 0;
        else if (!strcmp(argv[i], "--no-lll"))
            want_lll = 0;
        else if (!strcmp(argv[i], "--exact"))
            exact = 1;
        else if (!strcmp(argv[i], "--delta") && i + 1 < argc)
            delta = atof(argv[++i]);
        else if (!strcmp(argv[i], "--eta") && i + 1 < argc)
            eta = atof(argv[++i]);
        else if (argv[i][0] != '-' && !in)
            in = argv[i];
        else if (argv[i][0] != '-' && !out)
            out = argv[i];
        else
        {
            usage();
            return 2;
        }
    }
    if (!in || !out)
    {
        usage();
        return 2;
    }
    if (!(delta > 0.25 && delta < 1.0 && eta >= 0.5 && eta < sqrt(delta)))
    {
        fprintf(stderr, "xcheck: need 0.25 < delta < 1 and 0.5 <= eta < sqrt(delta)\n");
        return 2;
    }
    fmpz_mat_t B, C;
    if (read_mat(in, B))
    {
        fprintf(stderr, "xcheck: cannot read %s\n", in);
        return 2;
    }
    if (read_mat(out, C))
    {
        fprintf(stderr, "xcheck: cannot read %s\n", out);
        return 2;
    }
    if (B->r != C->r || B->c != C->c)
    {
        fprintf(stderr, "xcheck: %s is %ld x %ld but %s is %ld x %ld\n", in, (long) B->r,
                (long) B->c, out, (long) C->r, (long) C->c);
        return 2;
    }
    slong n = C->r;
    int ok = 1;
    double t;
    printf("{\"n\":%ld,\"d\":%ld,\"flint\":\"%s\"", (long) n, (long) C->c, flint_version);

    /* LLL conditions. */
    const char *lll = "not_checked";
    if (want_lll)
    {
        t = now();
        fmpz_lll_t fl;
        fmpz_lll_context_init(fl, delta, eta, Z_BASIS, APPROX);
        if (fmpz_lll_is_reduced_d(C, fl))
            lll = "certified_d";
        else if (fmpz_lll_is_reduced_mpfr(C, fl, 128))
            lll = "certified_mpfr128";
        else if (fmpz_lll_is_reduced_mpfr(C, fl, 512))
            lll = "certified_mpfr512";
        else if (exact)
            lll = fmpz_mat_is_reduced(C, delta, eta) ? "exact_true" : "exact_false";
        else
            lll = "uncertified";
        ok &= !strncmp(lll, "certified", 9) || !strcmp(lll, "exact_true");
        printf(",\"lll\":\"%s\",\"t_lll\":%.3f", lll, now() - t);
    }
    else
        printf(",\"lll\":\"not_checked\"");
    fflush(stdout);

    /* Same lattice. */
    if (want_lattice)
    {
        t = now();
        fmpz_t q;
        fmpz_init(q);
        int *isq = malloc(B->c * sizeof(int));
        slong *idcol = malloc(n * sizeof(slong));
        slong k = qary(B, q, isq, idcol);
        int by_qary = k > 0, by_hnf = want_hnf || !by_qary, same = 1;
        if (by_qary)
        {
            printf(",\"q\":\"");
            fmpz_print(q);
            printf("\",\"k\":%ld", (long) k);
            same &= check_qary(B, C, q, k, isq, idcol);
        }
        if (by_hnf)
        {
            fmpz_mat_t HB, HC;
            fmpz_mat_init(HB, B->r, B->c);
            fmpz_mat_init(HC, C->r, C->c);
            fmpz_mat_hnf(HB, B);
            fmpz_mat_hnf(HC, C);
            int same_hnf = fmpz_mat_equal(HB, HC);
            fmpz_mat_clear(HB);
            fmpz_mat_clear(HC);
            printf(",\"hnf\":\"%s\"", same_hnf ? "same" : "different");
            same &= same_hnf;
        }
        ok &= same;
        printf(",\"lattice\":\"%s\",\"lattice_by\":\"%s\",\"t_lattice\":%.3f",
               same ? "same" : "different",
               by_qary && by_hnf ? "qary+hnf" : (by_qary ? "qary" : "hnf"), now() - t);
        fmpz_clear(q);
        free(isq);
        free(idcol);
    }
    else
        printf(",\"lattice\":\"not_checked\"");
    fflush(stdout);

    /* The transformation. */
    if (tr)
    {
        t = now();
        fmpz_mat_t U, P;
        if (read_mat(tr, U) || U->r != n || U->c != n)
        {
            printf("}\n");
            fprintf(stderr, "xcheck: cannot read %s as a %ld x %ld matrix\n", tr, (long) n, (long) n);
            return 2;
        }
        fmpz_mat_init(P, n, B->c);
        fmpz_mat_mul(P, U, B);
        int product = fmpz_mat_equal(P, C);
        fmpz_t det;
        fmpz_init(det);
        fmpz_mat_det(det, U);
        int unimodular = fmpz_is_pm1(det);
        ok &= product && unimodular;
        printf(",\"u_times_input_is_output\":%s,\"det_u\":", product ? "true" : "false");
        if (fmpz_bits(det) < 63)
            fmpz_print(det);
        else
            printf("\"%ld bits\"", (long) fmpz_bits(det));
        printf(",\"transform\":\"%s\",\"t_transform\":%.3f", product && unimodular ? "ok" : "wrong",
               now() - t);
        fmpz_clear(det);
        fmpz_mat_clear(P);
        fmpz_mat_clear(U);
    }
    printf(",\"ok\":%s}\n", ok ? "true" : "false");
    fmpz_mat_clear(B);
    fmpz_mat_clear(C);
    flint_cleanup_master();
    return ok ? 0 : 1;
}
