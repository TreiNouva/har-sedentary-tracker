/**
 * Script pembuat Google Form User Testing
 * Proyek: Pelacak Waktu Duduk (HAR) - Final Project Deep Learning COMP6826001
 *
 * Cara pakai: tempel di script.google.com -> pilih fungsi buatFormUserTesting -> Run.
 * Hasil: 1 Google Form + 1 Google Sheet untuk menampung jawaban (di Drive kamu).
 * Link form & sheet muncul di Execution log.
 */

// ====== KONFIGURASI (boleh diubah) ======
const JUDUL_FORM = 'User Testing - Pelacak Waktu Duduk (HAR)';
const LINK_APLIKASI = 'https://har-sedentary-tracker.streamlit.app/';
const NAMA_TIM = 'Muhamad Fitra Kurnia & Xavier Michael Ang (BINUS, Deep Learning)';
const ESTIMASI_WAKTU = '10-15 menit';
// ========================================

function buatFormUserTesting() {
  const form = FormApp.create(JUDUL_FORM);

  form.setDescription(
    'Halo! Kami ' + NAMA_TIM + ' sedang menguji aplikasi web "Pelacak Waktu Duduk". ' +
    'Aplikasi ini membaca data sensor HP (accelerometer & gyroscope) lalu memakai model Deep Learning ' +
    'untuk mengenali aktivitas (duduk, berdiri, berjalan, berbaring, dll.) dan menghitung berapa lama kamu duduk.\n\n' +
    'Kamu akan diminta mencoba 3 tugas singkat di aplikasi, lalu mengisi penilaian. ' +
    'Perkiraan waktu: ' + ESTIMASI_WAKTU + '.\n\n' +
    'Link aplikasi: ' + LINK_APLIKASI + '\n' +
    '(Buka di laptop/PC lebih nyaman. Kalau aplikasi sedang "tidur", klik tombol untuk membangunkannya dan tunggu ±1 menit.)\n\n' +
    'Jawaban hanya dipakai untuk keperluan tugas kuliah dan dilaporkan secara anonim.'
  );
  form.setProgressBar(true);
  form.setCollectEmail(false);
  form.setAllowResponseEdits(false);
  form.setConfirmationMessage('Terima kasih banyak sudah membantu user testing kami! 🙏');

  // ---------- Bagian 1: Persetujuan & profil ----------
  form.addCheckboxItem()
    .setTitle('Persetujuan')
    .setHelpText('Centang untuk melanjutkan.')
    .setChoiceValues(['Saya bersedia ikut user testing ini dan jawaban saya dipakai secara anonim untuk laporan tugas kuliah.'])
    .setRequired(true);

  form.addTextItem()
    .setTitle('Nama / inisial (opsional)')
    .setRequired(false);

  form.addMultipleChoiceItem()
    .setTitle('Status kamu saat ini')
    .setChoiceValues(['Mahasiswa', 'Pekerja kantoran', 'Pelajar SMA/SMK'])
    .showOtherOption(true)
    .setRequired(true);

  form.addMultipleChoiceItem()
    .setTitle('Rentang usia')
    .setChoiceValues(['< 18', '18-22', '23-30', '31-40', '> 40'])
    .setRequired(true);

  form.addMultipleChoiceItem()
    .setTitle('Kira-kira berapa jam kamu duduk dalam sehari (kuliah/kerja/main HP)?')
    .setChoiceValues(['< 4 jam', '4-6 jam', '6-8 jam', '> 8 jam'])
    .setRequired(true);

  form.addMultipleChoiceItem()
    .setTitle('Perangkat yang kamu pakai untuk membuka aplikasi')
    .setChoiceValues(['Laptop / PC', 'HP', 'Tablet'])
    .setRequired(true);

  // ---------- Bagian 2: Tugas ----------
  const tugas = [
    {
      judul: 'Tugas 1 - Unggah data & lihat hasil',
      instruksi: 'Buka ' + LINK_APLIKASI + ', lalu unggah/pilih file data contoh (demo) yang tersedia. ' +
                 'Tunggu sampai muncul ringkasan dan timeline aktivitas.'
    },
    {
      judul: 'Tugas 2 - Baca informasi waktu duduk',
      instruksi: 'Dari hasil di aplikasi, temukan: (a) total waktu duduk, dan (b) durasi duduk terlama tanpa jeda. ' +
                 'Perhatikan juga apakah ada peringatan duduk terlalu lama.'
    },
    {
      judul: 'Tugas 3 - Unduh hasil prediksi',
      instruksi: 'Unduh hasil prediksi dalam bentuk file CSV dari aplikasi.'
    }
  ];

  tugas.forEach(function (t, i) {
    form.addPageBreakItem()
      .setTitle(t.judul)
      .setHelpText(t.instruksi);

    form.addMultipleChoiceItem()
      .setTitle('Apakah kamu berhasil menyelesaikan ' + t.judul.split(' - ')[0] + '?')
      .setChoiceValues(['Berhasil tanpa bantuan', 'Berhasil tapi sempat bingung', 'Tidak berhasil'])
      .setRequired(true);

    form.addScaleItem()
      .setTitle('Seberapa mudah tugas ini?')
      .setBounds(1, 5)
      .setLabels('Sangat sulit', 'Sangat mudah')
      .setRequired(true);

    if (i === 1) {
      form.addTextItem()
        .setTitle('Berapa total waktu duduk yang kamu lihat di aplikasi?')
        .setHelpText('Tulis sesuai yang tampil, misalnya "3,5 menit".')
        .setRequired(false);
    }

    form.addParagraphTextItem()
      .setTitle('Kendala / catatan untuk ' + t.judul.split(' - ')[0] + ' (opsional)')
      .setRequired(false);
  });

  // ---------- Bagian 3: Penilaian (Likert 1-5) ----------
  form.addPageBreakItem()
    .setTitle('Penilaian Aplikasi')
    .setHelpText('1 = Sangat tidak setuju, 5 = Sangat setuju');

  const pernyataan = [
    'Aplikasi ini mudah digunakan.',
    'Informasi total waktu duduk mudah dipahami.',
    'Timeline aktivitas membantu saya melihat kapan saya duduk, berdiri, atau bergerak.',
    'Peringatan duduk terlalu lama bermanfaat bagi saya.',
    'Tampilan aplikasi rapi dan jelas.',
    'Saya tertarik memakai aplikasi seperti ini untuk memantau kebiasaan duduk saya.'
  ];

  const grid = form.addGridItem()
    .setTitle('Seberapa setuju kamu dengan pernyataan berikut?')
    .setRows(pernyataan)
    .setColumns(['1', '2', '3', '4', '5'])
    .setRequired(true);

  // ---------- Bagian 4: Pertanyaan terbuka ----------
  form.addPageBreakItem()
    .setTitle('Masukan');

  form.addParagraphTextItem()
    .setTitle('Fitur atau bagian apa yang paling membantu?')
    .setRequired(true);

  form.addParagraphTextItem()
    .setTitle('Apa yang membingungkan atau perlu diperbaiki? Ada saran?')
    .setRequired(true);

  // ---------- Spreadsheet jawaban ----------
  const ss = SpreadsheetApp.create(JUDUL_FORM + ' (Jawaban)');
  form.setDestination(FormApp.DestinationType.SPREADSHEET, ss.getId());

  Logger.log('✅ Form berhasil dibuat!');
  Logger.log('Link untuk disebar (broadcast): ' + form.getPublishedUrl());
  Logger.log('Link pendek: ' + form.shortenFormUrl(form.getPublishedUrl()));
  Logger.log('Link edit form: ' + form.getEditUrl());
  Logger.log('Spreadsheet jawaban: ' + ss.getUrl());
}
