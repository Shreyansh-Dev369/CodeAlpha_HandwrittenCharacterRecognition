"""EMNIST ByClass dataset acquisition, IDX parsing, orientation, and validation."""

from inkvision.data.acquisition import (
    BYCLASS_FILENAMES,
    BYCLASS_MEMBERS,
    EMNIST_ARCHIVE_FILENAME,
    EMNIST_ARCHIVE_MD5,
    EMNIST_ARCHIVE_URL,
    EMNIST_OFFICIAL_PAGE,
    acquire_emnist_byclass,
    compute_file_hashes,
    download_with_resume,
    extract_byclass_files,
    verify_checksum,
)
from inkvision.data.idx import (
    IDX_IMAGE_MAGIC,
    IDX_LABEL_MAGIC,
    IdxImageHeader,
    IdxLabelHeader,
    build_class_mapping_records,
    iter_idx_image_chunks,
    parse_mapping_file,
    read_idx_image_header,
    read_idx_label_header,
    read_idx_labels,
)
from inkvision.data.orientation import (
    EMNIST_ORIENTATION_TRANSFORM,
    describe_orientation_transform,
    orient_emnist_image,
)
from inkvision.data.validation import (
    build_emnist_manifest,
    generate_preview_grids,
    validate_emnist_byclass,
    write_json_artifact,
)

__all__ = [
    "BYCLASS_FILENAMES",
    "BYCLASS_MEMBERS",
    "EMNIST_ARCHIVE_FILENAME",
    "EMNIST_ARCHIVE_MD5",
    "EMNIST_ARCHIVE_URL",
    "EMNIST_OFFICIAL_PAGE",
    "EMNIST_ORIENTATION_TRANSFORM",
    "IDX_IMAGE_MAGIC",
    "IDX_LABEL_MAGIC",
    "IdxImageHeader",
    "IdxLabelHeader",
    "acquire_emnist_byclass",
    "build_class_mapping_records",
    "build_emnist_manifest",
    "compute_file_hashes",
    "describe_orientation_transform",
    "download_with_resume",
    "extract_byclass_files",
    "generate_preview_grids",
    "iter_idx_image_chunks",
    "orient_emnist_image",
    "parse_mapping_file",
    "read_idx_image_header",
    "read_idx_label_header",
    "read_idx_labels",
    "validate_emnist_byclass",
    "verify_checksum",
    "write_json_artifact",
]
