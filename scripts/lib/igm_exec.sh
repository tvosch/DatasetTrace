# Run a command in the infini-gram-mini container. Source this file, then:
#
#   igm_exec python3 -m indexing.indexing ...
#
# IGM_RUNTIME picks how (default auto):
#   apptainer  apptainer exec $SIF (binds /gpfs and $TMPDIR)
#   native     the unpacked, patched container from scripts/make_native_rootfs.sh
#              ($IGM_NATIVE), run directly on the host: no overhead, but only
#              python3 and the indexing binaries are patched to run this way
#   proot      the same tree under proot (syscall tracing, so slower;
#              runs anything in the container, e.g. the compiler)
#   auto       apptainer if user namespaces are on, else native
# IGM_BIND_PY=FILE runs FILE instead of the container's indexing/indexing.py.
# Extra environment for the command: IGM_ENV=(VAR=value ...) (bash array).
#
# Paths must be the same inside and outside, as with apptainer --bind /gpfs:
# pass /gpfs/... paths (realpath), not the /scratch-shared or /projects links.

SIF=${SIF:-/projects/0/hpmlprjs/$USER/containers/infini_gram_mini.sif}
IGM_NATIVE=${IGM_NATIVE:-/scratch-shared/$USER/containers/igm_native}
IGM_PROOT=${IGM_PROOT:-/usr/libexec/apptainer/bin/proot}

igm_runtime() {
    local rt=${IGM_RUNTIME:-auto}
    if [ "$rt" = auto ]; then
        if [ "$(sysctl -n user.max_user_namespaces 2>/dev/null || echo 0)" -gt 0 ]; then
            rt=apptainer
        else
            rt=native
        fi
    fi
    echo "$rt"
}

# A copy of the indexing package with IGM_BIND_PY as indexing.py and links to
# the rest (indexing.py finds the binaries next to itself).
_igm_py_overlay() {
    local src=$1 dir
    dir=$(mktemp -d "${TMPDIR:-/tmp}/igm_py.XXXXXX")
    mkdir "$dir/indexing"
    local f
    for f in "$src"/indexing/*; do
        [ "$(basename "$f")" = indexing.py ] || ln -s "$f" "$dir/indexing/"
    done
    cp "$IGM_BIND_PY" "$dir/indexing/indexing.py"
    echo "$dir"
}

igm_exec() {
    local rt env=("${IGM_ENV[@]+"${IGM_ENV[@]}"}")
    rt=$(igm_runtime)
    case "$rt" in
    apptainer)
        local args=(--bind /gpfs)
        [ -n "${TMPDIR:-}" ] && args+=(--bind "$TMPDIR")
        [ -n "${IGM_BIND_PY:-}" ] &&
            args+=(--bind "$IGM_BIND_PY:/infini-gram-mini/src/indexing/indexing.py")
        local e
        for e in "${env[@]+"${env[@]}"}"; do args+=(--env "$e"); done
        apptainer exec "${args[@]}" "$SIF" "$@"
        ;;
    native)
        local src="$IGM_NATIVE/rootfs/infini-gram-mini/src" pypath
        [ -x "$IGM_NATIVE/bin/python3" ] ||
            { echo "igm_exec: no native rootfs at $IGM_NATIVE (run scripts/make_native_rootfs.sh)" >&2; return 1; }
        pypath=$src
        [ -n "${IGM_BIND_PY:-}" ] && pypath="$(_igm_py_overlay "$src"):$src"
        # LD_PRELOAD (Snellius preloads XALT) would put host libraries into
        # processes on the container's glibc; apptainer never saw them either.
        env -u LD_PRELOAD -u LD_LIBRARY_PATH \
            PATH="$IGM_NATIVE/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONPATH="$pypath" \
            "${env[@]+"${env[@]}"}" "$@"
        ;;
    proot)
        local r="$IGM_NATIVE/rootfs"
        local args=(-r "$r" -b /gpfs -b /proc -b /sys -b /dev -w "$(pwd -P)")
        [ -n "${TMPDIR:-}" ] && args+=(-b "$TMPDIR")
        [ -n "${IGM_BIND_PY:-}" ] &&
            args+=(-b "$IGM_BIND_PY:/infini-gram-mini/src/indexing/indexing.py")
        # The patched binaries load their libraries from the tree's /gpfs
        # path, which -b /gpfs covers.
        env -i HOME="$HOME" USER="$USER" TERM="${TERM:-dumb}" TMPDIR="${TMPDIR:-/tmp}" \
            PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
            PYTHONNOUSERSITE=1 PYTHONPATH=/infini-gram-mini/src \
            "${env[@]+"${env[@]}"}" "$IGM_PROOT" "${args[@]}" "$@"
        ;;
    *)
        echo "igm_exec: unknown IGM_RUNTIME=$rt" >&2
        return 1
        ;;
    esac
}
