#!/usr/bin/env bash
# Converts fastddsgen's code for NUSim's ground truth (NUSim mujoco/idl/nusim_msgs/msg/WorldSnapshot.idl, generated
# by NUSim's build into build-docker/idl_gen/nusim_msgs) to the Booster SDK's own FastDDS: its headers are under
# booster_fastdds/, its namespace is booster_eprosima, and its macros and MD5 class are renamed.
#   nusim/ground_truth/convert.sh ~/NUSim/mujoco/build-docker/idl_gen/nusim_msgs
set -euo pipefail
src="$1"
dest="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for f in WorldSnapshot.h WorldSnapshot.cxx WorldSnapshotCdrAux.hpp WorldSnapshotCdrAux.ipp \
         WorldSnapshotPubSubTypes.h WorldSnapshotPubSubTypes.cxx; do
    sed -e 's/\beprosima::/booster_eprosima::/g' \
        -e 's/^namespace eprosima {/namespace booster_eprosima {/' \
        -e 's|#include <fastcdr/|#include <booster_fastdds/fastcdr/|' \
        -e 's|#include <fastdds/|#include <booster_fastdds/fastdds/|' \
        -e 's|#include <fastrtps/|#include <booster_fastdds/fastrtps/|' \
        -e 's/\bGEN_API_VER\b/BOOSTER_FASTDDS_GEN_API_VER/g' \
        -e 's/\bFASTCDR_VERSION_MAJOR\b/BOOSTER_FASTCDR_VERSION_MAJOR/g' \
        -e 's/\bCDR_BE\b/BOOSTER_FASTDDS_CDR_BE/g' -e 's/\bCDR_LE\b/BOOSTER_FASTDDS_CDR_LE/g' \
        -e 's/\bMD5\b/BoosterFastddsMD5/g' \
        "$src/$f" > "$dest/$f"
done
