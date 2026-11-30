"""Train a jointly initialized pathology/Radiomics fusion teacher."""

from ct_radiomics_train import main


if __name__ == '__main__':
    main(teacher=True)
