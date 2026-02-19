(define (script-fu-batch-import askfolder)
(gimp-context-set-foreground '(255 255 255))
(gimp-context-set-background '(0 0 0))

(let* ((filelist (cadr (file-glob (string-append askfolder "\\*.png") 1))))
(let* ((filelist-xcf (cadr (file-glob (string-append askfolder "\\*.xcf") 1))))

(while (not (null? filelist)) 
(let* ((filename (car filelist)))
(let* ((image (gimp-file-load RUN-NONINTERACTIVE filename filename)))
;(if (not(= (car (gimp-image-base-type (car image))) 1)) (gimp-image-convert-grayscale (car image)))

(let* ((filename-xcf (string-append (substring filename 0 (- (string-length filename) 4)) ".xcf")))
(if (not (member filename-xcf filelist-xcf ))
(gimp-xcf-save RUN-NONINTERACTIVE (car image) (car (gimp-image-merge-visible-layers (car image) CLIP-TO-IMAGE)) filename-xcf filename-xcf)
)
(gimp-image-delete (car image))	
(let* ((image-xcf (gimp-file-load RUN-NONINTERACTIVE filename-xcf filename-xcf)))
(let*((layer (gimp-layer-new (car image-xcf) (car (gimp-image-width (car image-xcf))) (car(gimp-image-height (car image-xcf))) 3 "mask" 100 0)))

(gimp-display-new (car image-xcf))
(if ( < (car(gimp-image-get-layers (car image-xcf))) 2)
(gimp-image-add-layer (car image-xcf) (car layer) 0)
)
(set! filelist (cdr filelist))
 ))))))))

)
(script-fu-register
    "script-fu-batch-import"
    "Batch image import. . ."
    "Batch image import"
    "Fred"
    "copyleft 2021,Fred"
    "2021"
    ""

    SF-DIRNAME "Directory" "/var/tmp/images"
)

(script-fu-menu-register "script-fu-batch-import" "<Image>/Filters")
