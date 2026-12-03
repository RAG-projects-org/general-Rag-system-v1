from enum import Enum

class ResponseSignal(Enum):

    FILE_VALIDATED_SUCCESS = "file_validate_successfully"
    FILE_TYPE_NOT_SUPPORTED = "file type not supported"
    FILE_SIZE_TOO_BIG = "file size is too big"
    FILE_UPLOAD_SUCCESS = "file upload success"
    FILE_UPLOAD_FAILED = "file upload failed"

    PROCESSING_SUCCESS = "processing_success"
    PROCESSING_FAILED = "processing_failed"
    FILE_PROCESSING_REQUESTED = "file_processing_requested"
    FILE_NOT_FOUND = "file not found with this id or name"
    NO_FILES_TO_PROCESS = "no files to process"

    DATA_INDEXING_REQUESTED = "data_indexing_requested"
    INDEXING_SUCCESS = "indexing_success"
    INDEXING_FAILED = "indexing_failed"
    PROJECT_NOT_FOUND = "project_not_found"

