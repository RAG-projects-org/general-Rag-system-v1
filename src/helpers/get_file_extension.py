import os 

def get_file_extension(file_id):
    return os.path.splitext(file_id)[-1]