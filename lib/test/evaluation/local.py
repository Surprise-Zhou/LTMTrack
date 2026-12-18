from lib.test.evaluation.environment import EnvSettings

def local_env_settings():
    settings = EnvSettings()

    # Set your local paths here.

    settings.antiuav410_path = '/media/ckc/nvmek/test_datasets/Anti-UAV410'
    settings.davis_dir = ''
    settings.got10k_lmdb_path = '/media/ckc/nvmek/test_datasets/got10k_lmdb'
    settings.got10k_path = '/media/ckc/nvmek/test_datasets/got10k'
    settings.got_packed_results_path = ''
    settings.got_reports_path = ''
    settings.itb_path = '/media/ckc/nvmek/test_datasets/itb'
    settings.lasot_extension_subset_path = '/media/ckc/nvmek/test_datasets/lasot_extension_subset'
    settings.lasot_lmdb_path = '/media/ckc/nvmek/test_datasets/lasot_lmdb'
    settings.lasot_path = '/media/ckc/nvmek/test_datasets/lasot'
    settings.network_path = '/media/ckc/nvmek/ubuntu18/FocusTrack/output/test/networks'    # Where tracking networks are stored.
    settings.nfs_path = '/media/ckc/nvmek/test_datasets/nfs'
    settings.otb_path = '/media/ckc/nvmek/test_datasets/otb'
    settings.prj_dir = '/media/ckc/nvmek/ubuntu18/FocusTrack'
    settings.result_plot_path = '/media/ckc/nvmek/ubuntu18/FocusTrack/output/test/result_plots'
    settings.results_path = '/media/ckc/nvmek/ubuntu18/FocusTrack/output/test/tracking_results'    # Where to store tracking results
    settings.save_dir = '/media/ckc/nvmek/ubuntu18/FocusTrack/output'
    settings.segmentation_path = '/media/ckc/nvmek/ubuntu18/FocusTrack/output/test/segmentation_results'
    settings.tc128_path = '/media/ckc/nvmek/test_datasets/TC128'
    settings.tn_packed_results_path = ''
    settings.tnl2k_path = '/media/ckc/nvmek/test_datasets/tnl2k'
    settings.tpl_path = ''
    settings.trackingnet_path = '/media/ckc/nvmek/test_datasets/trackingnet'
    settings.uav_path = '/media/ckc/nvmek/test_datasets/uav'
    settings.vot18_path = '/media/ckc/nvmek/test_datasets/vot2018'
    settings.vot22_path = '/media/ckc/nvmek/test_datasets/vot2022'
    settings.vot_path = '/media/ckc/nvmek/test_datasets/VOT2019'
    settings.youtubevos_dir = ''

    return settings

