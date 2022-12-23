python create_dataset.py '1000b' true
python create_dataset_from_generated_ppm_files.py 'dataset1000b' 0 100 &
python create_dataset_from_generated_ppm_files.py 'dataset1000b' 100 200 &
python create_dataset_from_generated_ppm_files.py 'dataset1000b' 200 300 &
python create_dataset_from_generated_ppm_files.py 'dataset1000b' 300 400 &
wait
python create_dataset_from_generated_ppm_files.py 'dataset1000b' 400 500 &
python create_dataset_from_generated_ppm_files.py 'dataset1000b' 500 600 &
python create_dataset_from_generated_ppm_files.py 'dataset1000b' 600 700 &
python create_dataset_from_generated_ppm_files.py 'dataset1000b' 700 800 &
wait
python create_dataset_from_generated_ppm_files.py 'dataset1000b' 800 900 &
python create_dataset_from_generated_ppm_files.py 'dataset1000b' 900 1000 &