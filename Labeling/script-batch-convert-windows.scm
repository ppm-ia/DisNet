(define (script-fu-batch-convert askfolder)
(gimp-context-set-foreground '(255 255 255))
(gimp-context-set-background '(0 0 0))


(let* ((filelist (append (cadr (file-glob (string-append askfolder "\\*.jpg") 1)) (cadr (file-glob (string-append askfolder "\\*.jpeg") 1)) (cadr (file-glob (string-append askfolder "\\*.JPEG") 1)) (cadr (file-glob (string-append askfolder "\\*.JPG") 1)) (cadr (file-glob (string-append askfolder "\\*.tif") 1)) (cadr (file-glob (string-append askfolder "\\*.tiff") 1)) (cadr (file-glob (string-append askfolder "\\*.TIF") 1)) (cadr (file-glob (string-append askfolder "\\*.TIFF") 1)) (cadr (file-glob (string-append askfolder "\\*.bmp") 1)) (cadr (file-glob (string-append askfolder "\\*.BMP") 1)) (cadr (file-glob (string-append askfolder "\\*.PNG") 1)) (cadr (file-glob (string-append askfolder "\\*.png") 1)))))

(while (not (null? filelist)) 
(let* ((filename (car filelist)))
(let* ((image (car (gimp-file-load 1 filename filename)))
            (drawable (car (gimp-image-get-active-layer image))))
(if (= (car(gimp-drawable-is-gray (car(gimp-image-get-active-drawable image)))) 0)(gimp-image-convert-grayscale image))
(define basefilename (car(reverse (cdr (strbreakup (unbreakupstr (reverse (cdr (reverse (strbreakup (car(gimp-image-get-filename image)) ".")))) ".") "\\")))))
(define destination (string-append askfolder "\\png\\" basefilename ".png"))
(file-png-save-defaults 1 image drawable destination destination)
(set! filelist (cdr filelist))
))))


)
(script-fu-register
    "script-fu-batch-convert"
    "Batch image convert. . ."
    "Batch image convert"
    "Fred"
    "copyleft 2021,Fred"
    "2021"
    ""

    SF-DIRNAME "Directory" "/var/tmp/images"
)

(script-fu-menu-register "script-fu-batch-convert" "<Image>/Filters")
